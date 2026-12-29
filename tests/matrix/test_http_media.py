"""Encrypted MXC wire interoperability, real streaming caps and deadlines."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
from hashlib import sha256
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import nio
import pytest
from nio.durable.transport import HttpError

from mindroom.matrix.http_media import download_encrypted_http_body, upload_encrypted_http_body
from mindroom.matrix.http_protocol import EncryptedHttpBody, HttpProtocolError
from tests.matrix.http_wire_fixtures import MXC_BODY, MXC_CIPHERTEXT, MXC_PLAINTEXT

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from typing import BinaryIO

pytestmark = pytest.mark.asyncio


def _stream(*chunks: bytes, pause: float = 0) -> tuple[AsyncMock, Mock]:
    async def read(_chunk_size: int) -> AsyncIterator[bytes]:
        for chunk in chunks:
            if pause:
                await asyncio.sleep(pause)
            yield chunk

    release = Mock()
    response = SimpleNamespace(status=200, content=SimpleNamespace(iter_chunked=read), release=release)
    return AsyncMock(spec=nio.AsyncClient, send=AsyncMock(return_value=response), access_token="test"), release  # noqa: S106


async def test_p6_matrix_v2_browser_and_nio_interop_vector() -> None:
    body = EncryptedHttpBody.from_content(MXC_BODY)
    ciphertext = base64.b64decode(MXC_CIPHERTEXT)
    client, release = _stream(ciphertext[:12], ciphertext[12:])
    assert await download_encrypted_http_body(client, body, max_bytes=48, timeout_seconds=1) == base64.b64decode(
        MXC_PLAINTEXT,
    )
    assert body.to_content() == MXC_BODY
    method, path = client.send.await_args.args[:2]
    assert method == "GET"
    assert path == "/_matrix/client/v1/media/download/example.org/TestVectorMedia01?allow_remote=true"
    release.assert_called_once()


async def test_roundtrip_encrypts_before_uploading_and_downloads_ciphertext() -> None:
    client, _ = _stream()
    payload = b"HTTP request payload" * 2000
    uri = "mxc://example.org/media"
    ciphertext = b""

    async def upload(
        *,
        data_provider: Callable[[object, object], BinaryIO],
        content_type: str,
        filename: str,
        filesize: int,
    ) -> tuple[nio.UploadResponse, None]:
        nonlocal ciphertext
        assert content_type == "application/octet-stream"
        assert filename == "payload.bin.enc"
        ciphertext = data_provider(None, None).read()
        assert len(ciphertext) == len(payload) == filesize
        assert ciphertext != payload
        return nio.UploadResponse(uri), None

    client.upload.side_effect = upload
    body = await upload_encrypted_http_body(client, payload, max_bytes=len(payload), timeout_seconds=1)
    download_client, _ = _stream(ciphertext)
    assert body.url == uri
    assert (
        await download_encrypted_http_body(download_client, body, max_bytes=len(payload), timeout_seconds=1) == payload
    )


@pytest.mark.parametrize("uri", ["", "not-an-mxc-uri"])
async def test_missing_or_invalid_upload_uri_uses_upload_error(uri: str) -> None:
    client, _ = _stream()
    client.upload.return_value = nio.UploadResponse(uri), None
    with pytest.raises(HttpProtocolError) as failed:
        await upload_encrypted_http_body(client, b"a", max_bytes=48, timeout_seconds=1)
    assert failed.value.code == "mxc_upload_failed"
    if uri:
        assert isinstance(failed.value.__cause__, HttpProtocolError)
        assert failed.value.__cause__.code == "invalid_request"
    else:
        assert failed.value.__cause__ is None


async def test_n9_tamper_and_wrong_plaintext_length() -> None:
    ciphertext = base64.b64decode(MXC_CIPHERTEXT)
    client, _ = _stream(bytes([ciphertext[0] ^ 1]) + ciphertext[1:])
    with pytest.raises(HttpProtocolError) as flipped:
        await download_encrypted_http_body(
            client,
            EncryptedHttpBody.from_content(MXC_BODY),
            max_bytes=48,
            timeout_seconds=1,
        )
    assert flipped.value.code == "mxc_decrypt_failed"

    # A valid digest cannot substitute for the plaintext length check. An overrun is stopped earlier by Transport.
    short = ciphertext[:47]
    digest = base64.b64encode(sha256(short).digest()).decode().rstrip("=")
    client, _ = _stream(short)
    body = EncryptedHttpBody.from_content({**MXC_BODY, "hashes": {"sha256": digest}})
    with pytest.raises(HttpProtocolError) as mismatch:
        await download_encrypted_http_body(client, body, max_bytes=48, timeout_seconds=1)
    assert mismatch.value.code == "mxc_decrypt_failed"


async def test_n9_declared_size_overrun_hits_streaming_limit_before_decryption() -> None:
    # N9's 48-byte ciphertext overflows the declared-size cap at byte 48, before there is plaintext to verify.
    body = EncryptedHttpBody.from_content({**MXC_BODY, "size": 47})
    client, release = _stream()

    async def overrun(_chunk_size: int) -> AsyncIterator[bytes]:
        yield base64.b64decode(MXC_CIPHERTEXT)
        pytest.fail("An over-limit stream must not be read further")

    client.send.return_value.content.iter_chunked = overrun
    with pytest.raises(HttpProtocolError) as exceeded:
        await download_encrypted_http_body(client, body, max_bytes=48, timeout_seconds=1)
    assert exceeded.value.code == "body_too_large"
    release.assert_called_once()


async def test_non_success_media_download_uses_download_error() -> None:
    body = EncryptedHttpBody.from_content(MXC_BODY)
    client, release = _stream(b'{"errcode":"M_NOT_FOUND"}')
    client.send.return_value.status = 404

    with pytest.raises(HttpProtocolError) as failed:
        await download_encrypted_http_body(client, body, max_bytes=48, timeout_seconds=1)

    assert failed.value.code == "mxc_download_failed"
    assert isinstance(failed.value.__cause__, HttpError)
    release.assert_called_once()


async def test_entire_download_and_upload_have_one_deadline_each() -> None:
    client, release = _stream(*([b"a"] * 48), pause=0.005)
    with pytest.raises(HttpProtocolError) as timed_out:
        await download_encrypted_http_body(
            client,
            EncryptedHttpBody.from_content(MXC_BODY),
            max_bytes=48,
            timeout_seconds=0.03,
        )
    assert timed_out.value.code == "mxc_download_failed"
    release.assert_called_once()

    async def stall(**_kwargs: object) -> None:
        await asyncio.sleep(1)

    client.upload.side_effect = stall
    with pytest.raises(HttpProtocolError) as upload_timeout:
        await upload_encrypted_http_body(client, b"a", max_bytes=48, timeout_seconds=0.01)
    assert upload_timeout.value.code == "mxc_upload_failed"
