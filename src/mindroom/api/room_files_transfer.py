"""Direct HTTP room-file transfers."""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import secrets
from functools import partial
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from mindroom.api.client_sessions import presented_session
from mindroom.api.room_files_access import ReadAccess, RoomFileRoute, WriteAccess, refresh_access
from mindroom.api.workspace_files import RawResponse, RawTicket, file_io, raw_file_response, require_raw_ticket
from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.plugin_http import ClientUser
from mindroom.room_files import operations
from mindroom.room_files.access import require_write_permission
from mindroom.room_files.models import MAX_FILE_BYTES, EntryInfo, FileTooLargeError
from mindroom.workspace_files import raw

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from starlette.types import Receive, Scope, Send

    from mindroom.api.room_files_access import AuthorizedRoom
    from mindroom.room_files.models import VersionInfo

__all__ = [
    "create_raw_ticket",
    "head_raw_file",
    "read_raw_file",
    "router",
    "upload_file",
    "upload_file_version",
]

router = APIRouter(route_class=RoomFileRoute)
logger = logging.getLogger(__name__)

_RAW_TICKET_KEY = secrets.token_bytes(32)
_TICKET_SCOPE = "room-files:v1"
_RECHECK_SECONDS = 15


class _SelectVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_number: int | None = None


async def _upload(request: Request, context: AuthorizedRoom) -> tuple[AuthorizedRoom, bytes]:
    try:
        payload = await collect_bounded_bytes(request.stream(), max_bytes=MAX_FILE_BYTES)
    except ByteLimitExceededError:
        raise FileTooLargeError from None
    except StarletteHTTPException as error:
        if error.status_code == 413:
            raise FileTooLargeError from None
        raise
    checked = await refresh_access(request, ClientUser(context.access.actor_id), context.access.room_id)
    require_write_permission(checked.access)
    # These routes are direct-HTTP-only, and the bearer may have ended during the upload or Matrix read.
    presented_session(request)
    return checked, payload


@router.post("/upload", status_code=201)
async def upload_file(
    request: Request,
    context: WriteAccess,
    name: str,
    parent_id: str | None = None,
    mime_type: str | None = None,
) -> EntryInfo:
    """Create a file from an authenticated raw request body."""
    context, payload = await _upload(request, context)
    return await context.change(
        operations.create_file,
        name=name,
        parent_id=parent_id,
        mime_type=mime_type,
        content_bytes=payload,
    )


@router.put("/entries/{entry_id}/upload")
async def upload_file_version(
    request: Request,
    context: WriteAccess,
    entry_id: str,
    expected_etag: str,
    mime_type: str | None = None,
) -> EntryInfo:
    """Append a version from an authenticated raw request body."""
    context, payload = await _upload(request, context)
    return await context.change(
        operations.update_file,
        entry_id=entry_id,
        expected_etag=expected_etag,
        mime_type=mime_type,
        content_bytes=payload,
    )


def _root_id(root: Path) -> str:
    return hmac.digest(_RAW_TICKET_KEY, b"room-files-root\0" + os.fsencode(root), "sha256").hex()


async def _open_blob(
    context: AuthorizedRoom,
    entry_id: str,
    version_number: int | None,
) -> tuple[EntryInfo, VersionInfo, int]:
    return await file_io(
        partial(operations.open_file_blob, version_number=version_number),
        context.root,
        context.access.room_id,
        entry_id,
        discard=lambda opened: os.close(opened[2]),
    )


@router.post("/entries/{entry_id}/raw-ticket")
async def create_raw_ticket(
    response: Response,
    context: ReadAccess,
    entry_id: str,
    body: _SelectVersion | None = None,
) -> RawTicket:
    """Issue a short-lived ticket bound to one live entry and immutable version."""
    _, version, fd = await _open_blob(context, entry_id, None if body is None else body.version_number)
    os.close(fd)
    response.headers["Cache-Control"] = "no-store"
    return RawTicket(
        *raw.sign_raw_ticket(
            _RAW_TICKET_KEY,
            user_id=context.access.actor_id,
            room_id=context.access.room_id,
            agent_user_id=_TICKET_SCOPE,
            root_id=_root_id(context.root),
            path=f"{entry_id}/{version.version_number}",
            ttl_seconds=raw.DEFAULT_TICKET_TTL_SECONDS,
        ),
    )


class _RawAccessLostError(Exception):
    """An in-flight stream is no longer authorized to send more bytes."""


class _CheckedRawResponse(RawResponse):
    def __init__(
        self,
        fd: int,
        start: int,
        length: int,
        status_code: int,
        headers: dict[str, str],
        recheck: Callable[[], Awaitable[object]],
    ) -> None:
        super().__init__(fd, start, length, status_code, headers)
        self._recheck = recheck

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(_RECHECK_SECONDS)
            try:
                await self._recheck()
            except Exception as error:
                logger.warning("Room-file download access recheck failed (%s)", type(error).__name__)
                raise _RawAccessLostError from None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Check even while the client stalls a send. Once headers are out, denial must end the body, not send JSON.
        try:
            async with asyncio.TaskGroup() as group:
                watcher = group.create_task(self._watch())
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    watcher.cancel()
        except* (_RawAccessLostError, ClientDisconnect):
            pass


async def _raw_file(request: Request, room_id: str, entry_id: str, ticket: str | None) -> Response:
    claims = require_raw_ticket(_RAW_TICKET_KEY, ticket)
    claimed_entry, _, version = claims.path.partition("/")
    if (claims.room_id, claims.agent_user_id, claimed_entry) != (room_id, _TICKET_SCOPE, entry_id):
        raise HTTPException(403, "The raw file ticket is for another room or entry.")
    user = ClientUser(claims.user_id)

    async def checked() -> AuthorizedRoom:
        context = await refresh_access(request, user, room_id)
        if claims.root_id != _root_id(context.root):
            raise HTTPException(403, "The raw file ticket is for another runtime.")
        return context

    context = await checked()
    entry, info, fd = await _open_blob(context, entry_id, int(version))
    return await raw_file_response(
        request,
        fd,
        info.size_bytes,
        entry.name,
        partial(_CheckedRawResponse, recheck=checked),
    )


@router.get("/entries/{entry_id}/raw")
async def read_raw_file(request: Request, room_id: str, entry_id: str, ticket: str | None = None) -> Response:
    """Stream authorized immutable bytes, optionally using a single byte range."""
    return await _raw_file(request, room_id, entry_id, ticket)


@router.head("/entries/{entry_id}/raw")
async def head_raw_file(request: Request, room_id: str, entry_id: str, ticket: str | None = None) -> Response:
    """Return full raw download headers, ignoring Range."""
    return await _raw_file(request, room_id, entry_id, ticket)
