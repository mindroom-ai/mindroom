"""Matrix media transport helpers shared across handlers."""

from __future__ import annotations

import asyncio
import io
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeGuard
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

import nio
from aiohttp import ClientConnectionError, ClientResponse
from nio import crypto
from nio.durable.transport import HttpError, ResponseTooLarge, Transport
from nio.http import TransportResponse

from mindroom.constants import MID_TURN_MODE_KEY, RETAINED_MEDIA_MAX_BYTES, SUBMISSION_CONTENT_KEY
from mindroom.llm.media import canonical_mime_type
from mindroom.logging_config import get_logger
from mindroom.matrix.encrypted_file import encrypted_file_content
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.state_failures import response_http_status
from mindroom.model_selection import THREAD_MODEL_CONTENT_KEY

__all__ = [
    "MATRIX_MEDIA_EVENT_TYPES",
    "AudioMessageEvent",
    "FileMessageEvent",
    "FileOrVideoMessageEvent",
    "ImageMessageEvent",
    "MatrixMediaDispatchEvent",
    "MatrixMediaEvent",
    "MatrixMediaUpstreamError",
    "cached_homeserver_max_upload_size",
    "carried_media_content",
    "decrypt_media_bytes",
    "download_media_bytes",
    "download_mxc_bytes",
    "extract_media_caption",
    "fetch_matrix_thumbnail",
    "format_byte_size",
    "homeserver_max_upload_size",
    "is_audio_message_event",
    "is_encrypted_media_event_source",
    "is_file_message_event",
    "is_file_or_video_message_event",
    "is_image_message_event",
    "is_matrix_media_dispatch_event",
    "is_matrix_media_msgtype",
    "is_retryable_upload_error",
    "is_video_message_event",
    "matrix_profile_avatar_uri",
    "media_filename",
    "media_mime_type",
    "media_payload_exceeds_limit",
    "media_size_exceeds_limit",
    "parse_matrix_media_dispatch_event_source",
    "parse_matrix_media_event_source",
    "prepare_media_upload",
    "resolve_image_mime_type",
    "transport_closed_for_shutdown",
    "upload_content_uri",
    "upload_http_status",
    "upload_media_bytes",
]

logger = get_logger(__name__)


type ImageMessageEvent = nio.RoomMessageImage | nio.RoomEncryptedImage
type FileMessageEvent = nio.RoomMessageFile | nio.RoomEncryptedFile
type _VideoMessageEvent = nio.RoomMessageVideo | nio.RoomEncryptedVideo
type FileOrVideoMessageEvent = FileMessageEvent | _VideoMessageEvent
type AudioMessageEvent = nio.RoomMessageAudio | nio.RoomEncryptedAudio
type MatrixMediaDispatchEvent = ImageMessageEvent | FileOrVideoMessageEvent
type MatrixMediaEvent = MatrixMediaDispatchEvent | AudioMessageEvent

_IMAGE_MESSAGE_EVENT_TYPES = (nio.RoomMessageImage, nio.RoomEncryptedImage)
_FILE_MESSAGE_EVENT_TYPES = (nio.RoomMessageFile, nio.RoomEncryptedFile)
_VIDEO_MESSAGE_EVENT_TYPES = (nio.RoomMessageVideo, nio.RoomEncryptedVideo)
_FILE_OR_VIDEO_MESSAGE_EVENT_TYPES = (*_FILE_MESSAGE_EVENT_TYPES, *_VIDEO_MESSAGE_EVENT_TYPES)
_AUDIO_MESSAGE_EVENT_TYPES = (nio.RoomMessageAudio, nio.RoomEncryptedAudio)
_MATRIX_MEDIA_DISPATCH_EVENT_TYPES = (*_IMAGE_MESSAGE_EVENT_TYPES, *_FILE_OR_VIDEO_MESSAGE_EVENT_TYPES)
MATRIX_MEDIA_EVENT_TYPES = (*_MATRIX_MEDIA_DISPATCH_EVENT_TYPES, *_AUDIO_MESSAGE_EVENT_TYPES)
_MATRIX_MEDIA_MSGTYPES = frozenset({"m.image", "m.audio", "m.video", "m.file"})
_DURABLE_UPLOAD_RETRY_SECONDS = 10.0
# A rate limit, or a gateway that cannot reach the homeserver while it restarts.
_DURABLE_UPLOAD_RETRY_STATUSES = frozenset({429, 502, 503, 504})
_AVATAR_MAX_BYTES = 1024 * 1024
_AVATAR_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_EXIF_ORIENTATION_TAG = 274
_EXIF_ROTATED_ORIENTATIONS = frozenset({5, 6, 7, 8})
_MAX_UPLOAD_SIZE_CACHE: WeakKeyDictionary[nio.AsyncClient, int] = WeakKeyDictionary()


class MatrixMediaUpstreamError(RuntimeError):
    """A Matrix profile or thumbnail request failed upstream."""


@dataclass(frozen=True)
class _ImageMimeResolution:
    """Resolved MIME metadata for image payload bytes."""

    effective_mime_type: str | None
    declared_mime_type: str | None
    detected_mime_type: str | None
    is_mismatch: bool


def is_image_message_event(event: object) -> TypeGuard[ImageMessageEvent]:
    """Return whether *event* is a Matrix image message."""
    return isinstance(event, _IMAGE_MESSAGE_EVENT_TYPES)


def is_file_message_event(event: object) -> TypeGuard[FileMessageEvent]:
    """Return whether *event* is a Matrix file message."""
    return isinstance(event, _FILE_MESSAGE_EVENT_TYPES)


def is_video_message_event(event: object) -> TypeGuard[_VideoMessageEvent]:
    """Return whether *event* is a Matrix video message."""
    return isinstance(event, _VIDEO_MESSAGE_EVENT_TYPES)


def is_file_or_video_message_event(event: object) -> TypeGuard[FileOrVideoMessageEvent]:
    """Return whether *event* is a Matrix file or video message."""
    return is_file_message_event(event) or is_video_message_event(event)


def is_audio_message_event(event: object) -> TypeGuard[AudioMessageEvent]:
    """Return whether *event* is a Matrix audio message."""
    return isinstance(event, _AUDIO_MESSAGE_EVENT_TYPES)


def is_matrix_media_dispatch_event(event: object) -> TypeGuard[MatrixMediaDispatchEvent]:
    """Return whether *event* is image, file, or video media."""
    return is_image_message_event(event) or is_file_or_video_message_event(event)


def is_matrix_media_msgtype(msgtype: object) -> bool:
    """Return whether one msgtype names standard Matrix media.

    Senders write msgtype, and edits install it unvalidated, so a value that is not text is never media.
    """
    return isinstance(msgtype, str) and msgtype in _MATRIX_MEDIA_MSGTYPES


def is_encrypted_media_event_source(event_source: Mapping[str, Any]) -> bool:
    """Return whether one event source contains standard encrypted media."""
    content = event_source.get("content")
    return (
        event_source.get("type") == "m.room.message"
        and isinstance(content, Mapping)
        and is_matrix_media_msgtype(content.get("msgtype"))
        and "file" in content
    )


def parse_matrix_media_event_source(
    event_source: Mapping[str, Any],
) -> MatrixMediaEvent | nio.BadEvent | None:
    """Parse one Matrix event source through nio's correct media validation path."""
    normalized_source = {key: value for key, value in event_source.items() if isinstance(key, str)}
    try:
        parsed_event = (
            nio.RoomMessage.parse_decrypted_event(normalized_source)
            if is_encrypted_media_event_source(normalized_source)
            else nio.RoomMessage.parse_event(normalized_source)
        )
    except Exception:
        return None
    return parsed_event if isinstance(parsed_event, (*MATRIX_MEDIA_EVENT_TYPES, nio.BadEvent)) else None


def parse_matrix_media_dispatch_event_source(
    event_source: Mapping[str, Any],
) -> MatrixMediaDispatchEvent | None:
    """Parse one Matrix event source into image/file/video media when possible."""
    parsed_event = parse_matrix_media_event_source(event_source)
    return parsed_event if is_matrix_media_dispatch_event(parsed_event) else None


def upload_content_uri(upload_result: object) -> str | None:
    """Return the MXC URI from a direct or tuple-shaped nio upload response."""
    upload_response = upload_result[0] if isinstance(upload_result, tuple) else upload_result
    if isinstance(upload_response, nio.UploadResponse) and upload_response.content_uri:
        return str(upload_response.content_uri)
    return None


def format_byte_size(size_bytes: int) -> str:
    """Return a concise, byte-stable human-readable byte size."""
    for unit, threshold in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if size_bytes >= threshold:
            return f"{size_bytes / threshold:.1f} {unit}"
    return f"{size_bytes} B"


def cached_homeserver_max_upload_size(client: nio.AsyncClient) -> int | None:
    """Return the cached ``m.upload.size`` limit for ``client``, if known."""
    return _MAX_UPLOAD_SIZE_CACHE.get(client)


async def homeserver_max_upload_size(client: nio.AsyncClient, *, force_refresh: bool = False) -> int | None:
    """Return the homeserver's advertised ``m.upload.size`` limit in bytes, cached per client.

    Pass ``force_refresh=True`` to bypass and refresh or evict any cached limit before rejecting an upload.
    Fails open to ``None`` when the homeserver omits the limit, returns an error, or the client
    cannot query the content repository configuration. Failures are not cached so transient errors recover.
    """
    if force_refresh:
        _MAX_UPLOAD_SIZE_CACHE.pop(client, None)
    elif (cached := _MAX_UPLOAD_SIZE_CACHE.get(client)) is not None:
        return cached

    try:
        response = await client.content_repository_config()
    except Exception as error:
        logger.debug("homeserver_upload_limit_fetch_failed", error=str(error))
        return None

    if (
        isinstance(response, nio.ContentRepositoryConfigResponse)
        and isinstance(response.upload_size, int)
        and response.upload_size > 0
    ):
        _MAX_UPLOAD_SIZE_CACHE[client] = response.upload_size
        return response.upload_size

    if isinstance(response, nio.ContentRepositoryConfigError):
        logger.debug("homeserver_upload_limit_error_response", error=str(response))
    return None


def _is_upstream_matrix_error(response: nio.ErrorResponse) -> bool:
    if response.status_code == "M_NOT_FOUND":
        return False
    if response.status_code is not None:
        return True
    if isinstance(response.transport_response, TransportResponse):
        http_status = response.transport_response.status_code
    elif isinstance(response.transport_response, ClientResponse):
        http_status = response.transport_response.status
    else:
        http_status = None
    return http_status == 429 or (http_status is not None and http_status >= 500)


def matrix_profile_avatar_uri(response: object) -> str | None:
    """Return a profile avatar URI while preserving typed Matrix failures."""
    if isinstance(response, nio.ProfileGetResponse):
        return response.avatar_url
    if isinstance(response, nio.ProfileGetError) and _is_upstream_matrix_error(response):
        raise MatrixMediaUpstreamError
    return None


async def fetch_matrix_thumbnail(
    client: nio.AsyncClient,
    mxc_uri: object,
) -> tuple[bytes, str] | None:
    """Fetch one bounded raster thumbnail from a validated Matrix content URI."""
    if not isinstance(mxc_uri, str):
        return None
    try:
        uri = urlsplit(mxc_uri)
    except ValueError:
        return None
    if (
        uri.scheme != "mxc"
        or not uri.netloc
        or not uri.path.strip("/")
        or uri.path.count("/") != 1
        or uri.query
        or uri.fragment
    ):
        return None
    thumbnail = await client.thumbnail(uri.netloc, uri.path[1:], width=96, height=96)
    if isinstance(thumbnail, nio.ThumbnailError):
        if _is_upstream_matrix_error(thumbnail):
            raise MatrixMediaUpstreamError
        return None
    if (
        not isinstance(thumbnail, nio.ThumbnailResponse)
        or not isinstance(thumbnail.body, bytes)
        or not 0 < len(thumbnail.body) <= _AVATAR_MAX_BYTES
        or thumbnail.content_type not in _AVATAR_MIME_TYPES
    ):
        return None
    return thumbnail.body, thumbnail.content_type


def media_size_exceeds_limit(size_bytes: int) -> bool:
    """Return whether a media size exceeds the runtime ingestion cap."""
    return size_bytes > RETAINED_MEDIA_MAX_BYTES


def media_payload_exceeds_limit(media_bytes: bytes | None) -> bool:
    """Return whether a Matrix media payload exceeds the runtime ingestion cap."""
    return media_bytes is not None and media_size_exceeds_limit(len(media_bytes))


@dataclass(frozen=True, slots=True)
class _PreparedMediaUpload:
    """Upload bytes and metadata after the caller has resolved room encryption."""

    media_bytes: bytes
    mimetype: str
    data: bytes
    content_type: str
    filename: str
    encryption_keys: dict[str, Any] | None

    def info(self) -> dict[str, Any]:
        """Build Matrix event info, decoding image dimensions only for callers that send it."""
        return {
            "size": len(self.media_bytes),
            "mimetype": self.mimetype,
            **_image_dimensions(self.media_bytes, self.mimetype),
        }

    def encrypted_file_content(self, *, url: str) -> dict[str, Any] | None:
        """Build the Matrix encrypted-file object with the given MXC ``url``, or None for unencrypted uploads."""
        if self.encryption_keys is None:
            return None
        return encrypted_file_content(
            url=url,
            key=self.encryption_keys["key"],
            iv=self.encryption_keys["iv"],
            hashes=self.encryption_keys["hashes"],
            mime_type=self.mimetype,
            size=len(self.media_bytes),
        )


def _image_dimensions(media_bytes: bytes, mimetype: str) -> dict[str, int]:
    """Return displayed image dimensions so clients size previews instead of cropping them."""
    if not mimetype.startswith("image/"):
        return {}
    # Keep the image decoder lazy during slim worker startup.
    from PIL import Image, UnidentifiedImageError  # noqa: PLC0415

    try:
        with Image.open(io.BytesIO(media_bytes)) as image:
            width, height = image.size
            # A PNG whose eXIf chunk follows its image data decodes the whole raster to read EXIF.
            if image.format == "PNG" and "exif" not in image.info:
                return {"w": width, "h": height}
            orientation = image.getexif().get(_EXIF_ORIENTATION_TAG)
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError):
        return {}
    if orientation in _EXIF_ROTATED_ORIENTATIONS:
        width, height = height, width
    return {"w": width, "h": height}


def prepare_media_upload(
    media_bytes: bytes,
    *,
    filename: str,
    mimetype: str,
    encrypt: bool,
) -> _PreparedMediaUpload:
    """Prepare media without discovering room state, uploading, or handling failures."""
    upload_bytes, encryption_keys = (
        crypto.attachments.encrypt_attachment(media_bytes) if encrypt else (media_bytes, None)
    )
    return _PreparedMediaUpload(
        media_bytes=media_bytes,
        mimetype=mimetype,
        data=upload_bytes,
        content_type="application/octet-stream" if encrypt else mimetype,
        filename=f"{filename}.enc" if encrypt else filename,
        encryption_keys=encryption_keys,
    )


def transport_closed_for_shutdown(client: nio.AsyncClient) -> bool:
    """Distinguish a deliberate shutdown fence or closing durable session from a poisoned client."""
    session = getattr(client, "_durable_session", None)
    return (
        session is not None
        and (getattr(session, "closing", False) is True or getattr(session, "closed", False) is True)
    ) or getattr(client, "process_shutdown_transport_fenced", False) is True


def upload_http_status(response: nio.UploadError) -> int | None:
    """Recover the HTTP status even when a proxy sent no Matrix error body."""
    status = response_http_status(response)
    if status is None:
        raw_status = getattr(response.transport_response, "status", None)
        status = raw_status if isinstance(raw_status, int) else None
    return status


def is_retryable_upload_error(response: object) -> TypeGuard[nio.UploadError]:
    """Match rate limits and gateway outages for live uploads and outbox recovery."""
    return isinstance(response, nio.UploadError) and (
        response.status_code == "M_LIMIT_EXCEEDED" or upload_http_status(response) in _DURABLE_UPLOAD_RETRY_STATUSES
    )


async def upload_media_bytes(
    client: nio.AsyncClient,
    upload_bytes: bytes,
    *,
    content_type: str,
    filename: str,
    durable: bool = False,
    room_id: str | None = None,
) -> tuple[nio.UploadResponse | nio.UploadError, dict[str, object] | None]:
    """Upload an in-memory byte payload through nio's callback-based upload API.

    A ``durable`` caller freezes what the upload produced, so a homeserver that stays unreachable or rate limiting
    past nio's retry bound is waited out instead of failing the upload. ``room_id`` names the room in its log.
    """

    def data_provider(_monitor: object, _data: object) -> io.BytesIO:
        return io.BytesIO(upload_bytes)

    while True:
        try:
            result = await client.upload(
                data_provider=data_provider,
                content_type=content_type,
                filename=filename,
                filesize=len(upload_bytes),
            )
        except (ClientConnectionError, TimeoutError) as error:
            if not durable:
                raise
            error_type = type(error).__name__
        else:
            if not durable:
                return result
            response = result[0]
            if not is_retryable_upload_error(response):
                return result
            error_type = response.status_code or f"HTTP {upload_http_status(response)}"
        logger.warning("matrix_upload_waiting_for_homeserver", room_id=room_id, error_type=error_type)
        await asyncio.sleep(_DURABLE_UPLOAD_RETRY_SECONDS)


def _event_id_for_log(event: nio.RoomMessageMedia | nio.RoomEncryptedMedia) -> str | None:
    event_id = event.event_id
    return event_id if isinstance(event_id, str) else None


def media_filename(event: nio.RoomMessageMedia | nio.RoomEncryptedMedia) -> str | None:
    """Prefer the explicit Matrix media filename over the event body, which may be a caption."""
    source = event.source
    content = source.get("content") if isinstance(source, dict) else None
    filename = content.get("filename") if isinstance(content, dict) else None
    if isinstance(filename, str) and filename:
        return filename
    return event.body if isinstance(event.body, str) and event.body else None


def media_mime_type(event: nio.RoomMessageMedia | nio.RoomEncryptedMedia) -> str | None:
    """Extract MIME type from Matrix media events."""
    if isinstance(event, nio.RoomEncryptedMedia):
        mimetype = event.mimetype
        if isinstance(mimetype, str) and mimetype:
            return mimetype

    source = event.source
    content = source.get("content", {}) if isinstance(source, dict) else {}
    info = content.get("info", {}) if isinstance(content, dict) else {}
    mimetype = info.get("mimetype") if isinstance(info, dict) else None
    return mimetype if isinstance(mimetype, str) and mimetype else None


def _sniff_image_mime_type(media_bytes: bytes | None) -> str | None:
    """Best-effort image MIME detection from file signatures."""
    if not media_bytes:
        return None
    mime_type: str | None = None
    if media_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        mime_type = "image/png"
    elif media_bytes.startswith(b"\xff\xd8\xff"):
        mime_type = "image/jpeg"
    elif media_bytes.startswith((b"GIF87a", b"GIF89a")):
        mime_type = "image/gif"
    elif len(media_bytes) >= 12 and media_bytes.startswith(b"RIFF") and media_bytes[8:12] == b"WEBP":
        mime_type = "image/webp"
    elif media_bytes.startswith(b"BM"):
        mime_type = "image/bmp"
    elif media_bytes.startswith((b"II*\x00", b"MM\x00*")):
        mime_type = "image/tiff"
    return mime_type


def resolve_image_mime_type(media_bytes: bytes | None, declared_mime_type: str | None) -> _ImageMimeResolution:
    """Resolve effective image MIME type with byte-signature fallback."""
    normalized_declared = canonical_mime_type(declared_mime_type)
    detected_mime_type = _sniff_image_mime_type(media_bytes)
    is_mismatch = (
        detected_mime_type is not None and normalized_declared is not None and detected_mime_type != normalized_declared
    )
    return _ImageMimeResolution(
        effective_mime_type=detected_mime_type or normalized_declared,
        declared_mime_type=normalized_declared,
        detected_mime_type=detected_mime_type,
        is_mismatch=is_mismatch,
    )


def extract_media_caption(
    event: nio.RoomMessageMedia | nio.RoomEncryptedMedia,
    *,
    default: str,
) -> str:
    """Extract user caption from Matrix media event content using MSC2530 semantics."""
    source = event.source
    content = source.get("content", {}) if isinstance(source, dict) else {}
    filename = content.get("filename")
    body = event.body
    if isinstance(filename, str) and filename and isinstance(body, str) and body and filename != body:
        return body
    return default


def carried_media_content(event: nio.RoomMessageMedia | nio.RoomEncryptedMedia) -> dict[str, Any]:
    """Return what a text event rebuilt from this media event keeps of its content.

    Mentions, relation, and composer metadata are carried unchanged; consumers validate them.
    """
    source = event.source
    content = source.get("content") if isinstance(source, dict) else None
    if not isinstance(content, dict):
        return {}
    carried = {key: content[key] for key in ("m.mentions", "m.relates_to") if isinstance(content.get(key), dict)}
    if SUBMISSION_CONTENT_KEY in content:
        carried[SUBMISSION_CONTENT_KEY] = content[SUBMISSION_CONTENT_KEY]
    if MID_TURN_MODE_KEY in content:
        carried[MID_TURN_MODE_KEY] = content[MID_TURN_MODE_KEY]
    # A voice event rebuilt for dispatch can get a new relation; check the original.
    if THREAD_MODEL_CONTENT_KEY in content and not EventInfo.from_event(source).is_edit:
        carried[THREAD_MODEL_CONTENT_KEY] = content[THREAD_MODEL_CONTENT_KEY]
    return carried


def decrypt_media_bytes(encrypted_bytes: bytes, *, key: str, sha256: str, iv: str) -> bytes:
    """Verify the ciphertext SHA-256, then decrypt with the given key and IV.

    Raises nio's ``EncryptionError`` on a digest mismatch or an undecodable key or IV,
    and ``binascii.Error`` when the SHA-256 is not valid base64.
    A well-formed wrong key or IV yields garbage, so callers must validate the plaintext.
    """
    return crypto.attachments.decrypt_attachment(encrypted_bytes, key, sha256, iv)


def _decrypt_encrypted_media_bytes(
    event: nio.RoomEncryptedMedia,
    encrypted_bytes: bytes,
) -> bytes | None:
    """Decrypt encrypted Matrix media payload bytes."""
    try:
        key = event.source["content"]["file"]["key"]["k"]
        sha256 = event.source["content"]["file"]["hashes"]["sha256"]
        iv = event.source["content"]["file"]["iv"]
    except (KeyError, TypeError):
        logger.exception("Encrypted media payload missing decryption fields", event_id=_event_id_for_log(event))
        return None

    try:
        return decrypt_media_bytes(encrypted_bytes, key=key, sha256=sha256, iv=iv)
    except Exception:
        logger.exception("Media decryption failed", event_id=_event_id_for_log(event))
        return None


async def download_mxc_bytes(
    client: nio.AsyncClient,
    mxc_url: str,
    *,
    max_bytes: int,
    request_timeout: float | None = None,
) -> bytes | None:
    """Download one MXC payload, abandoning it as soon as it passes ``max_bytes``.

    nio's ``download`` holds the whole body before a caller can measure it, so this streams it instead.
    ``request_timeout`` overrides the client's total request timeout; ``0`` removes the total cap while
    ``MindRoomAsyncClient`` still bounds connect and read stalls by ``request_timeout``.
    """
    server_name, separator, media_id = mxc_url.removeprefix("mxc://").partition("/")
    if not mxc_url.startswith("mxc://") or not server_name or not separator or not media_id:
        logger.error("invalid_mxc_url", mxc_url=mxc_url)
        return None
    method, path = nio.Api.download(server_name, media_id)
    try:
        return await Transport(client, max_bytes).request(method, path, request_timeout=request_timeout)
    except HttpError as error:
        logger.warning("mxc_download_failed", mxc_url=mxc_url, status=error.status, errcode=error.errcode)
    except ResponseTooLarge:
        logger.warning("mxc_payload_exceeds_byte_limit", mxc_url=mxc_url, limit_bytes=max_bytes)
    return None


async def download_media_bytes(
    client: nio.AsyncClient,
    event: nio.RoomMessageMedia | nio.RoomEncryptedMedia,
) -> bytes | None:
    """Download and decrypt Matrix media payload bytes."""
    try:
        # Like nio's own download, a large file on a slow link may take longer than the client's request timeout.
        downloaded_bytes = await download_mxc_bytes(
            client,
            event.url,
            max_bytes=RETAINED_MEDIA_MAX_BYTES,
            request_timeout=0,
        )
    except Exception:
        logger.exception("Error downloading media")
        return None
    if downloaded_bytes is None:
        return None

    if isinstance(event, nio.RoomEncryptedMedia):
        return _decrypt_encrypted_media_bytes(event, downloaded_bytes)
    return downloaded_bytes
