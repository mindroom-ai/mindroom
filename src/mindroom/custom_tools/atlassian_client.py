"""Atlassian Cloud REST access through the api.atlassian.com OAuth gateway.

Every error raised here is safe to hand to a model: it carries a short code, a fixed
message, and non-sensitive details, never a request URL, header, or response body.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import unquote, urljoin, urlsplit

import httpx

from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.logging_config import get_logger
from mindroom.oauth import atlassian_sites
from mindroom.oauth.atlassian_sites import (
    MAX_UNAUTHORIZED_BODY_BYTES,
    AtlassianAccessRejectedError,
    AtlassianError,
    AtlassianSite,
    AtlassianSitePin,
    accessible_sites,
    bearer_headers,
    bounded_body,
    decode_json_response,
    select_site,
    send_json,
    status_error,
    transport_error,
    unauthorized_error,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.oauth.atlassian import AtlassianProduct

__all__ = [
    "AtlassianAccessRejectedError",
    "AtlassianError",
    "AtlassianSite",
    "AtlassianSitePin",
    "accessible_sites",
    "download",
    "request_json",
    "select_site",
    "upload_multipart",
]

logger = get_logger(__name__)

_GATEWAY_HOST = "api.atlassian.com"
_GATEWAY_ORIGIN = f"https://{_GATEWAY_HOST}"
# Attachment downloads redirect to signed media URLs, which are fetched without the OAuth bearer.
_MEDIA_HOSTS = frozenset({"api.media.atlassian.com"})
_MAX_DOWNLOAD_REDIRECTS = 3
_DOWNLOAD_DEADLINE_SECONDS = 120.0
_UPLOAD_DEADLINE_SECONDS = 120.0
_UPLOAD_TIMEOUT = httpx.Timeout(connect=20.0, read=60.0, write=120.0, pool=20.0)
# Any media type, but no content coding, so the byte limit counts the bytes actually received.
_DOWNLOAD_HEADERS = {"Accept": "*/*", "Accept-Encoding": "identity"}
# Path segments that are plain words are logged as they are; anything else could be an identifier.
_LOGGED_PATH_WORD_PATTERN = re.compile(r"[A-Za-z_-]{1,40}")


class _SignedMediaUrlLogFilter(logging.Filter):
    """Drop the signature query from httpx request logs for Atlassian media downloads."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                arg.copy_with(query=None) if isinstance(arg, httpx.URL) and arg.host in _MEDIA_HOSTS else arg
                for arg in record.args
            )
        return True


_HTTPX_LOGGER = logging.getLogger("httpx")
if not any(isinstance(log_filter, _SignedMediaUrlLogFilter) for log_filter in _HTTPX_LOGGER.filters):
    _HTTPX_LOGGER.addFilter(_SignedMediaUrlLogFilter())


@dataclass(frozen=True, slots=True)
class _AtlassianDownload:
    """Bytes and untrusted response metadata from one bounded binary download."""

    content: bytes
    content_type: str | None
    content_disposition: str | None


def _gateway_prefix(product: AtlassianProduct, site: AtlassianSite) -> str:
    return f"/ex/{product}/{site.cloud_id}/"


async def request_json(
    access_token: str,
    site: AtlassianSite,
    product: AtlassianProduct,
    method: str,
    path: str,
    *,
    params: Mapping[str, str | int] | None = None,
    json_body: object = None,
) -> object:
    """Call one product REST path on the pinned site and return its decoded JSON."""
    url = f"{_GATEWAY_ORIGIN}{_gateway_prefix(product, site)}{path.lstrip('/')}"
    return await send_json(method, url, access_token, params=params, json_body=json_body)


async def upload_multipart(
    access_token: str,
    site: AtlassianSite,
    product: AtlassianProduct,
    method: str,
    path: str,
    *,
    files: Mapping[str, tuple[str, bytes, str]],
    data: Mapping[str, str] | None = None,
    extra_headers: Mapping[str, str] | None = None,
) -> object:
    """Send attachment bytes only to the pinned gateway, with a bounded JSON response and total deadline."""
    url = f"{_GATEWAY_ORIGIN}{_gateway_prefix(product, site)}{path.lstrip('/')}"
    headers = httpx.Headers(extra_headers)
    headers.update(bearer_headers(access_token))
    # Confluence needs the comment's charset on the part itself. A None filename makes it a form field.
    text_parts = {name: (None, value, "text/plain; charset=utf-8") for name, value in (data or {}).items()}
    try:
        async with (
            asyncio.timeout(_UPLOAD_DEADLINE_SECONDS),
            atlassian_sites.new_http_client() as client,
            client.stream(
                method,
                url,
                headers=headers,
                files={**text_parts, **files},
                timeout=_UPLOAD_TIMEOUT,
                follow_redirects=False,
            ) as response,
        ):
            status_code = response.status_code
            content = None
            if response.is_success:
                content = await bounded_body(response, atlassian_sites.MAX_JSON_RESPONSE_BYTES)
            elif status_code == 401:
                content = await bounded_body(response, MAX_UNAUTHORIZED_BODY_BYTES)
    except (TimeoutError, httpx.TimeoutException):
        raise AtlassianError(
            code="request_timeout",
            message=f"The Atlassian upload timed out (at most {_UPLOAD_DEADLINE_SECONDS:.0f} seconds).",
        ) from None
    except httpx.HTTPError as exc:
        raise transport_error(exc) from None
    if not httpx.codes.is_success(status_code):
        # Only inspect the 401 body to distinguish a missing scope; never echo provider upload errors.
        error = status_error(status_code, content)
        error.details.pop("messages", None)
        raise error
    return decode_json_response(content)


def _fully_unquoted(segment: str) -> str | None:
    """Decode a path segment until stable, so nested encoding cannot hide separators; None if it never settles."""
    for _ in range(4):
        decoded = unquote(segment)
        if decoded == segment:
            return segment
        segment = decoded
    return None


def _is_gateway_url(url: str, gateway_prefix: str) -> bool:
    """Return whether url is this product and site's gateway path, the only destination for the bearer."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    if (
        parts.scheme != "https"
        or parts.hostname != _GATEWAY_HOST
        or parts.username is not None
        or parts.password is not None
        or port not in (None, 443)
        or not parts.path.startswith(gateway_prefix)
    ):
        return False
    for segment in parts.path.split("/"):
        decoded = _fully_unquoted(segment)
        if decoded is None or decoded in {".", ".."} or any(char in decoded for char in "/\\;"):
            return False
    return True


def _path_shape(url: str) -> str:
    """Return a URL's path without query or parameters, with every non-word segment masked."""
    path = urlsplit(url).path.split(";", 1)[0]
    return "/".join(
        segment if not segment or _LOGGED_PATH_WORD_PATTERN.fullmatch(segment) else "*" for segment in path.split("/")
    )


def _redirect_rejected(message: str, host: str | None = None) -> AtlassianError:
    atlassian_host = host if host and host.endswith((".atlassian.com", ".atlassian.net")) else None
    return AtlassianError(code="redirect_rejected", message=message, redirect_host=atlassian_host)


def _redirect_target(current_url: str, location: str | None, gateway_prefix: str) -> str:
    """Resolve one redirect, allowing only the same gateway path or the Atlassian media service."""
    if not location:
        msg = "Atlassian returned a download redirect without a location."
        raise _redirect_rejected(msg)
    try:
        target = urljoin(current_url, location)
        parts = urlsplit(target)
        port = parts.port
    except ValueError:
        msg = "Atlassian returned a malformed download redirect."
        raise _redirect_rejected(msg) from None
    host = parts.hostname
    if _is_gateway_url(target, gateway_prefix) or (
        parts.scheme == "https"
        and host in _MEDIA_HOSTS
        and parts.username is None
        and parts.password is None
        and port in (None, 443)
    ):
        return target
    msg = "Atlassian redirected the download to an unsupported location."
    raise _redirect_rejected(msg, host)


def _download_status_error(status_code: int, *, from_gateway: bool) -> AtlassianError:
    """Describe a failed hop by status only; error bodies can echo signed URLs."""
    if not from_gateway:
        return AtlassianError(
            code="download_failed",
            message="The Atlassian media service rejected the download.",
            status_code=status_code,
        )
    if status_code in {403, 404}:
        # A usable grant always carries the download scope, so this is a page, attachment, or site permission.
        return AtlassianError(
            code="attachment_unavailable",
            message="Atlassian did not allow this attachment download. It may not exist, or the connected account "
            "may lack permission to view this page, its attachments, or this site.",
            status_code=status_code,
        )
    return AtlassianError(
        code="download_failed",
        message="Atlassian rejected the attachment download.",
        status_code=status_code,
    )


async def download(
    access_token: str,
    site: AtlassianSite,
    product: AtlassianProduct,
    path: str,
    *,
    max_bytes: int,
    max_bytes_setting: str | None,
) -> _AtlassianDownload:
    """Download one binary gateway path, following at most a few Atlassian-controlled redirects.

    A body over max_bytes fails with a message naming max_bytes_setting, the setting that raises it,
    or, when it is None, reporting max_bytes as MindRoom's fixed attachment limit.

    The bearer goes only to this product and site's gateway path, never to a media host.
    No hop receives another hop's cookies, and content-coded bodies are rejected before decoding.
    """
    gateway_prefix = _gateway_prefix(product, site)
    url = f"{_GATEWAY_ORIGIN}{gateway_prefix}{path.lstrip('/')}"
    try:
        async with asyncio.timeout(_DOWNLOAD_DEADLINE_SECONDS), atlassian_sites.new_http_client() as client:
            for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
                from_gateway = _is_gateway_url(url, gateway_prefix)
                # A cookie set by one hop, even for a parent domain, must not reach the next.
                client.cookies.clear()
                headers = dict(_DOWNLOAD_HEADERS)
                if from_gateway:
                    headers["Authorization"] = f"Bearer {access_token}"
                # Each hop is checked before it is followed, whatever the client default is.
                async with client.stream("GET", url, headers=headers, follow_redirects=False) as response:
                    # Enough to follow a live chain without logging a signed URL or an identifier.
                    logger.debug(
                        "atlassian_download_hop",
                        host=urlsplit(url).hostname,
                        path_shape=_path_shape(url),
                        status_code=response.status_code,
                        bearer_sent=from_gateway,
                    )
                    if response.is_redirect:
                        url = _redirect_target(url, response.headers.get("location"), gateway_prefix)
                        continue
                    if from_gateway and response.status_code == 401:
                        # Only a gateway 401 body is read, to find a missing-scope message; URLs are scrubbed from it.
                        raise unauthorized_error(await bounded_body(response, MAX_UNAUTHORIZED_BODY_BYTES))
                    if not response.is_success:
                        raise _download_status_error(response.status_code, from_gateway=from_gateway)
                    return await _bounded_download(response, max_bytes, max_bytes_setting)
    except TimeoutError:
        raise AtlassianError(
            code="download_timeout",
            message=f"The download did not finish within {_DOWNLOAD_DEADLINE_SECONDS:.0f} seconds.",
        ) from None
    except httpx.HTTPError as exc:
        raise AtlassianError(code="download_failed", message=f"The download failed ({type(exc).__name__}).") from None
    raise AtlassianError(code="redirect_rejected", message="Atlassian redirected the download too many times.")


def _too_large(max_bytes: int, max_bytes_setting: str | None) -> AtlassianError:
    if max_bytes_setting is None:
        return AtlassianError(
            code="attachment_too_large",
            message=f"The attachment exceeds MindRoom's {max_bytes}-byte attachment limit.",
            max_bytes=max_bytes,
        )
    return AtlassianError(
        code="attachment_too_large",
        message=f"The attachment is larger than the {max_bytes}-byte download limit. "
        f"An operator can raise the limit with {max_bytes_setting}.",
        max_bytes=max_bytes,
        limit_setting=max_bytes_setting,
    )


async def _bounded_download(
    response: httpx.Response,
    max_bytes: int,
    max_bytes_setting: str | None,
) -> _AtlassianDownload:
    """Read the raw body, rejecting content coding and stopping as soon as it passes max_bytes."""
    encoding = response.headers.get("content-encoding", "").strip().lower()
    if encoding not in {"", "identity"}:
        raise AtlassianError(
            code="download_failed",
            message="Atlassian returned a content-encoded download, which is not supported.",
        )
    declared = response.headers.get("content-length", "").strip()
    if declared.isdecimal() and int(declared) > max_bytes:
        raise _too_large(max_bytes, max_bytes_setting)
    try:
        content = await collect_bounded_bytes(response.aiter_raw(), max_bytes=max_bytes)
    except ByteLimitExceededError:
        raise _too_large(max_bytes, max_bytes_setting) from None
    return _AtlassianDownload(
        content=content,
        content_type=response.headers.get("content-type"),
        content_disposition=response.headers.get("content-disposition"),
    )
