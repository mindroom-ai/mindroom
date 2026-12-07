"""Stream bounded encrypted HTTP sidecars through Matrix's media repository."""
# These exceptions take closed protocol codes, not interpolated messages.
# ruff: noqa: EM101

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

import nio
from aiohttp import ClientError
from nio.durable.transport import ResponseTooLarge, Transport

from mindroom.matrix.http_protocol import MEDIA_MIMETYPE, EncryptedHttpBody, HttpProtocolError
from mindroom.matrix.media import decrypt_media_bytes, prepare_media_upload, upload_content_uri, upload_media_bytes

if TYPE_CHECKING:
    type _MediaError = Literal["mxc_download_failed", "mxc_decrypt_failed", "mxc_upload_failed", "body_too_large"]

__all__ = ["HttpMediaError", "download_encrypted_http_body", "upload_encrypted_http_body"]


class HttpMediaError(HttpProtocolError):
    """One encrypted sidecar could not be transferred or verified."""

    def __init__(self, code: _MediaError) -> None:
        super().__init__(code)


async def upload_encrypted_http_body(
    client: nio.AsyncClient,
    payload: bytes,
    *,
    max_bytes: int,
    timeout_seconds: float,
) -> EncryptedHttpBody:
    """Upload only ciphertext; the key and authenticated descriptor travel separately inside Olm."""
    if not 1 <= len(payload) <= max_bytes:
        raise HttpMediaError("body_too_large")
    try:
        async with asyncio.timeout(timeout_seconds):
            prepared = prepare_media_upload(payload, filename="payload.bin", mimetype=MEDIA_MIMETYPE, encrypt=True)
            result = await upload_media_bytes(
                client,
                prepared.data,
                content_type=prepared.content_type,
                filename=prepared.filename,
            )
            if (url := upload_content_uri(result)) is None:
                raise HttpMediaError("mxc_upload_failed")
            return EncryptedHttpBody.from_content(prepared.encrypted_file_content(url=url))
    except (ClientError, nio.LocalProtocolError, TimeoutError, HttpProtocolError) as exc:
        raise HttpMediaError("mxc_upload_failed") from exc


async def download_encrypted_http_body(
    client: nio.AsyncClient,
    body: EncryptedHttpBody,
    *,
    max_bytes: int,
    timeout_seconds: float,
) -> bytes:
    """Cap ciphertext before buffering it and verify its authenticated digest and exact plaintext length."""
    if body.size > max_bytes:
        raise HttpMediaError("body_too_large")
    server_name, _, media_id = body.url.removeprefix("mxc://").partition("/")
    try:
        async with asyncio.timeout(timeout_seconds):
            encrypted = await Transport(client, body.size).request(
                *nio.Api.download(server_name, media_id),
                request_timeout=timeout_seconds,
            )
    except ResponseTooLarge as exc:
        raise HttpMediaError("body_too_large") from exc
    except (ClientError, nio.LocalProtocolError, TimeoutError) as exc:
        raise HttpMediaError("mxc_download_failed") from exc
    try:
        payload = decrypt_media_bytes(encrypted, key=body.key.k, sha256=body.hashes.sha256, iv=body.iv)
    except (nio.EncryptionError, ValueError) as exc:
        raise HttpMediaError("mxc_decrypt_failed") from exc
    if len(payload) != body.size:
        raise HttpMediaError("mxc_decrypt_failed")
    return payload
