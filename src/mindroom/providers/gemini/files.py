"""Gemini Files API uploads for local audio, video, and media too large to send inline.

Only the Gemini API has a Files API; Vertex AI requests inline their media instead.
Each upload is named after its content and type, so a later request for the same attachment reuses the
active upload instead of sending the file again, until the Files API expires it.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import TYPE_CHECKING

from aiohttp import TraceConfig
from google.genai.errors import APIError
from google.genai.types import FileState

from mindroom.llm.errors import InvalidRequest
from mindroom.llm.request_context import check_model_dispatch

if TYPE_CHECKING:
    from pathlib import Path

    import httpx
    import httpx2
    from aiohttp import ClientSession, TraceRequestHeadersSentParams
    from google.genai import Client

_PROCESSING_POLL_SECONDS = 2.0
# The Gemini API answers 403 for a file name that does not exist in the project.
_MISSING_FILE_STATUSES = frozenset({403, 404})
_ALREADY_EXISTS_STATUS = 409
# Files API names are ``files/`` plus at most 40 lowercase alphanumeric characters.
_NAME_LENGTH = 40
_UPLOAD_COMMAND = "x-goog-upload-command"


async def _check_aiohttp_upload(
    _session: ClientSession,
    _context: object,
    params: TraceRequestHeadersSentParams,
) -> None:
    if params.headers.get(_UPLOAD_COMMAND, "").startswith("upload"):
        check_model_dispatch()


async def _check_httpx_upload(request: httpx.Request | httpx2.Request) -> None:
    if request.headers.get(_UPLOAD_COMMAND, "").startswith("upload"):
        check_model_dispatch()


_UPLOAD_TRACE = TraceConfig()
_UPLOAD_TRACE.on_request_headers_sent.append(_check_aiohttp_upload)
_UPLOAD_TRACE.freeze()


async def _guard_upload_requests(client: Client) -> None:
    """Install a stateless hook on the SDK's actual transport, retaining its TLS, proxy, and pooling settings."""
    # google-genai does not provide a per-upload send callback. Its pinned resumable uploader uses these same clients
    # for every chunk and retry, long after the upload session was requested.
    api = client._api_client
    if api._use_aiohttp():
        traces = (await api._get_aiohttp_session()).trace_configs
        if _UPLOAD_TRACE not in traces:
            traces.append(_UPLOAD_TRACE)
        return
    http = api._async_httpx_client
    assert http is not None  # The non-Vertex Files API uses aiohttp or the async HTTPX client.
    loop_client = getattr(http, "_client_for_running_loop", None)
    if loop_client is not None and getattr(http, "_per_loop", False):
        http = loop_client()
    hooks = http.event_hooks["request"]
    if _check_httpx_upload not in hooks:
        hooks.append(_check_httpx_upload)


def _content_name(path: Path, mime_type: str) -> str:
    """Return the Files API name for the content and MIME type of ``path``; reads the whole file."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, lambda: hashlib.sha256(f"{mime_type}\0".encode()))
    return f"files/{digest.hexdigest()[:_NAME_LENGTH]}"


async def uploaded_file_uri(client: Client, path: Path, mime_type: str, *, provider: str) -> str:
    """Return the URI of the active upload of ``path``, uploading it unless the same content is already there.

    SDK API and transport errors propagate for the adapter to normalize, so a timeout or reset during the upload
    (aiohttp raises both as ``OSError``) stays retryable; an upload the Files API cannot process, or a file that
    disappears before it is sent, raises ``InvalidRequest``.
    """
    try:
        name = await asyncio.to_thread(_content_name, path, mime_type)
    except OSError as error:
        msg = f"The attachment {path.name} could not be read for upload"
        raise InvalidRequest(msg, provider=provider) from error
    try:
        file = await client.aio.files.get(name=name)
    except APIError as error:
        if error.code not in _MISSING_FILE_STATUSES:
            raise
        file = None
    if file is None:
        await _guard_upload_requests(client)
        check_model_dispatch()
        try:
            file = await client.aio.files.upload(file=path, config={"name": name, "mime_type": mime_type})
        except APIError as error:
            if error.code != _ALREADY_EXISTS_STATUS:
                raise
            # A concurrent request uploaded the same content first.
            file = await client.aio.files.get(name=name)
        except (KeyError, ValueError, FileNotFoundError) as error:
            # The SDK raises KeyError and ValueError when the upload session never returns an upload URL or
            # never finalizes, and FileNotFoundError when the file vanished after its name was computed.
            msg = f"The Gemini Files API upload of {path.name} did not complete"
            raise InvalidRequest(msg, provider=provider) from error
    while file.state == FileState.PROCESSING:
        await asyncio.sleep(_PROCESSING_POLL_SECONDS)
        file = await client.aio.files.get(name=name)
    if file.state != FileState.ACTIVE or not file.uri:
        msg = f"The Gemini Files API could not process {path.name}"
        raise InvalidRequest(msg, provider=provider)
    return file.uri


__all__ = ["uploaded_file_uri"]
