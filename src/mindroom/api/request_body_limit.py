"""Request body size limit for the dashboard API, which FastAPI decodes before routes authenticate callers."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = ["RequestBodyLimitMiddleware"]

_MAX_REQUEST_BODY_BYTES = 16 * 1024 * 1024
# Knowledge uploads are parsed only after authentication, then stream to disk under their own per-file limit.
_KNOWLEDGE_UPLOAD_PATH = re.compile(r"/api/knowledge/bases/[^/]+/upload")
_TOO_LARGE_DETAIL = f"Request body exceeds {_MAX_REQUEST_BODY_BYTES} bytes"
# A 16 MiB armored key export needs space for JSON escaping of line breaks and the passphrase.
_KEY_IMPORT_PATH = re.compile(r"/api/connections/agents/[^/]+/matrix-device/keys/?")
_KEY_IMPORT_BODY_BYTES = 17 * 1024 * 1024


class RequestBodyLimitMiddleware:
    """Answer 413 once a request body exceeds the limit, whether declared up front or streamed."""

    def __init__(self, app: ASGIApp, *, knowledge_uploads: bool = True) -> None:
        """Limit ``app``'s request bodies; ``knowledge_uploads`` leaves the API's knowledge uploads to their own limit."""
        self.app = app
        self.knowledge_uploads = knowledge_uploads

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass through requests whose bodies stay within the limit."""
        if scope["type"] != "http" or (self.knowledge_uploads and _KNOWLEDGE_UPLOAD_PATH.fullmatch(scope["path"])):
            await self.app(scope, receive, send)
            return
        max_bytes = (
            _KEY_IMPORT_BODY_BYTES
            if scope["method"] == "POST" and _KEY_IMPORT_PATH.fullmatch(scope["path"])
            else _MAX_REQUEST_BODY_BYTES
        )
        detail = (
            _TOO_LARGE_DETAIL if max_bytes == _MAX_REQUEST_BODY_BYTES else f"Request body exceeds {max_bytes} bytes"
        )
        declared = next((value for name, value in scope["headers"] if name == b"content-length"), b"")
        # A length with more significant digits than the limit is over it, and converting it could exceed
        # Python's integer-string digit limit.
        significant = declared.lstrip(b"0")
        if declared.isdigit() and (len(significant) > len(str(max_bytes)) or int(significant or b"0") > max_bytes):
            await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
            return
        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_bytes:
                    # FastAPI re-raises HTTPException from body reads, so the route answers 413.
                    raise HTTPException(status_code=413, detail=detail)
            return message

        await self.app(scope, bounded_receive, send)
