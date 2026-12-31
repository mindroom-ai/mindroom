"""Download the media URLs a route does not send, in one pipeline stage inside the media fallback.

Tools such as image generators return media as URLs. A route sends the URLs of the kinds in ``Capabilities.url_media``
for the provider to fetch. This stage downloads the rest via ``fetch_public_url_with_tls_context``, not the pooled
model client, and sends its bytes instead, subject to a per-download size cap. A URL that cannot be downloaded raises
``InvalidRequest`` naming its media item, and a provider that cannot fetch a URL rejects the request, so the media
fallback replaces that media with its note instead of the model answering about media it never saw.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx2

from mindroom.llm.errors import InvalidRequest
from mindroom.llm.media import Audio, File, Image, Video, canonical_mime_type, named_by_resource, url_file_name
from mindroom.logging_config import get_logger
from mindroom.outbound_http.public_fetch import PublicFetchError, fetch_public_url_with_tls_context
from mindroom.redaction import redact_url_credentials
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import MediaKind, ModelProvider, ModelRequest, StreamEvent

__all__ = ["remote_media_stream"]

logger = get_logger(__name__)

# Media at a URL larger than this gets the media fallback's note instead of being sent.
_DOWNLOAD_LIMIT_BYTES = 20 * 1024 * 1024


async def remote_media_stream(inner: ModelProvider, request: ModelRequest) -> AsyncIterator[StreamEvent]:
    """Stream ``request`` with every media URL ``inner`` does not send replaced by the bytes behind it.

    Messages without such a URL pass as they are; the others are copies, so the caller's messages never change.
    """
    url_media = inner.capabilities.url_media
    if inner.capabilities.native_client_video:
        # The adapter can offer only local sources; never turn an external URL into a client-readable source.
        video: frozenset[MediaKind] = frozenset({"video"})
        url_media |= video
    provider = inner.identity.provider
    messages = [await _with_downloads(message, url_media, provider) for message in request.messages]
    events = inner.stream(replace(request, messages=messages))
    async with closing_async_stream(events):
        async for event in events:
            yield event


async def _with_downloads(message: Message, url_media: frozenset[MediaKind], provider: str) -> Message:
    images = await _downloaded_all(message.images, "image", url_media, provider)
    audio = await _downloaded_all(message.audio, "audio", url_media, provider)
    videos = await _downloaded_all(message.videos, "video", url_media, provider)
    files = await _downloaded_all(message.files, "file", url_media, provider)
    if images is message.images and audio is message.audio and videos is message.videos and files is message.files:
        return message
    return replace(message, images=images, audio=audio, videos=videos, files=files)


async def _downloaded_all[T: (Image, Audio, Video, File)](
    items: Sequence[T] | None,
    kind: MediaKind,
    url_media: frozenset[MediaKind],
    provider: str,
) -> Sequence[T] | None:
    """Return ``items``, or a list with every URL among them downloaded unless the route sends ``kind`` by URL."""
    if not items or kind in url_media or all(item.url is None for item in items):
        return items
    return [await _downloaded(item, kind, provider) for item in items]


async def _downloaded[T: (Image, Audio, Video, File)](item: T, kind: MediaKind, provider: str) -> T:
    """Return ``item`` with the bytes at its URL in place of the URL, keeping the type the URL named for it."""
    url = item.url
    if url is None:
        return item
    data, declared = await _download(url, kind, provider, item.id)
    return replace(named_by_resource(item, url_file_name(url), declared), url=None, content=data)


async def _download(url: str, kind: MediaKind, provider: str, media_id: str) -> tuple[bytes, str | None]:
    """Return the bytes at ``url`` and the MIME type the server declared, reading at most the download limit.

    Only public HTTP(S) destinations are allowed, including redirects. A failure names ``media_id`` as rejected.
    Use the model clients' TLS trust policy for both proxied and direct downloads.
    """
    try:
        fetched = await fetch_public_url_with_tls_context(
            url,
            max_bytes=_DOWNLOAD_LIMIT_BYTES,
            use_env_proxy=True,
            ssl_context_factory=httpx2.create_ssl_context,
        )
    except PublicFetchError as error:
        _log_unavailable(url, kind, error)
        msg = f"The {kind} at a remote URL could not be downloaded for the model"
        raise InvalidRequest(msg, provider=provider, rejected_media=frozenset({media_id})) from error
    if not fetched.content:
        msg = f"The {kind} at a remote URL is empty"
        raise InvalidRequest(msg, provider=provider, rejected_media=frozenset({media_id}))
    return fetched.content, canonical_mime_type(fetched.content_type)


def _log_unavailable(url: str, kind: MediaKind, error: PublicFetchError) -> None:
    """Log a failed download without repeating URL credentials, query, or fragment."""
    logged_url = redact_url_credentials(url)
    parsed = urlsplit(logged_url)
    if not parsed.scheme or not parsed.netloc:
        logged_url = None  # Relative URLs are not redacted by redact_url_credentials.
    if error.status_code is not None:
        logger.warning("remote_media_unavailable", kind=kind, url=logged_url, status_code=error.status_code)
    else:
        logger.warning("remote_media_unavailable", kind=kind, url=logged_url, error=str(error))
