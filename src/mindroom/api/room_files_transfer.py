"""Direct HTTP room-file transfers and background retention maintenance."""

from __future__ import annotations

import asyncio
import hmac
import os
import secrets
from contextlib import asynccontextmanager, closing, suppress
from functools import partial
from threading import Event
from typing import TYPE_CHECKING

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict
from starlette.requests import ClientDisconnect

from mindroom.api.client_sessions import presented_session
from mindroom.api.room_files_access import ReadAccess, RoomFileRoute, WriteAccess, refresh_access
from mindroom.api.workspace_files import RawResponse, RawTicket, file_io
from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.logging_config import get_logger
from mindroom.plugin_http import ClientUser
from mindroom.room_files import operations, store
from mindroom.room_files.access import require_write_permission
from mindroom.room_files.models import MAX_FILE_BYTES, EntryInfo, FileTooLargeError, RoomFilesError
from mindroom.workspace_files import raw

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from starlette.types import Receive, Scope, Send

    from mindroom.api.room_files_access import AuthorizedRoom
    from mindroom.constants import RuntimePaths
    from mindroom.room_files.models import VersionInfo

__all__ = [
    "create_raw_ticket",
    "head_raw_file",
    "read_raw_file",
    "room_files_maintenance",
    "router",
    "upload_file",
    "upload_file_version",
]

router = APIRouter(route_class=RoomFileRoute)

_RAW_TICKET_KEY = secrets.token_bytes(32)
_TICKET_SCOPE = "room-files:v1"
_RECHECK_SECONDS = 15
_MAINTENANCE_SECONDS = 3600
logger = get_logger(__name__)


class _SelectVersion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_number: int | None = None


async def _upload(request: Request, context: AuthorizedRoom) -> tuple[AuthorizedRoom, bytes]:
    try:
        payload = await collect_bounded_bytes(request.stream(), max_bytes=MAX_FILE_BYTES)
    except ByteLimitExceededError:
        raise FileTooLargeError from None
    except HTTPException as error:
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
        recheck: Callable[[], Awaitable[None]],
    ) -> None:
        super().__init__(fd, start, length, status_code, headers)
        self._recheck = recheck

    async def _watch(self) -> None:
        while True:
            await asyncio.sleep(_RECHECK_SECONDS)
            try:
                await self._recheck()
            except (RoomFilesError, HTTPException):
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
    if not ticket:
        raise HTTPException(401, "A raw file ticket is required.")
    try:
        claims = raw.verify_raw_ticket(_RAW_TICKET_KEY, ticket)
    except raw.InvalidRawTicketError:
        raise HTTPException(401, "The raw file ticket is invalid or expired.") from None
    claimed_entry, _, version = claims.path.partition("/")
    if (claims.room_id, claims.agent_user_id, claimed_entry) != (room_id, _TICKET_SCOPE, entry_id):
        raise HTTPException(403, "The raw file ticket is for another room or entry.")
    user = ClientUser(claims.user_id)

    async def checked() -> AuthorizedRoom:
        context = await refresh_access(request, user, room_id)
        if claims.root_id != _root_id(context.root):
            raise HTTPException(403, "The raw file ticket is for another runtime.")
        return context

    async def recheck() -> None:
        await checked()

    context = await checked()
    entry, info, fd = await _open_blob(context, entry_id, int(version))
    return await _raw_reply(request, entry, info, fd, recheck)


async def _raw_reply(
    request: Request,
    entry: EntryInfo,
    info: VersionInfo,
    fd: int,
    recheck: Callable[[], Awaitable[None]],
) -> Response:
    streaming = False
    try:
        headers = {
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Accept-Ranges": "bytes",
        }
        size = info.size_bytes
        start, end, status = 0, size - 1, 200
        if request.method == "GET" and "if-range" not in request.headers:
            try:
                byte_range = raw.parse_byte_range(request.headers.get("range"), size)
            except raw.UnsatisfiableRangeError:
                headers.update({"Content-Range": f"bytes */{size}", "Content-Length": "0"})
                return Response(status_code=416, headers=headers)
            if byte_range is not None:
                start, end, status = byte_range.start, byte_range.end, 206
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        length = end - start + 1
        media_type, disposition = raw.sniff_safe_media(entry.name, await file_io(os.pread, fd, 4096, 0))
        headers.update(
            {
                "Content-Type": media_type,
                "Content-Disposition": raw.content_disposition(disposition, entry.name),
                "Content-Length": str(length),
            },
        )
        if request.method == "HEAD" or length == 0:
            return Response(status_code=status, headers=headers)
        response = _CheckedRawResponse(fd, start, length, status, headers, recheck)
        streaming = True
        return response
    finally:
        if not streaming:
            os.close(fd)


@router.get("/entries/{entry_id}/raw")
async def read_raw_file(request: Request, room_id: str, entry_id: str, ticket: str | None = None) -> Response:
    """Stream authorized immutable bytes, optionally using a single byte range."""
    return await _raw_file(request, room_id, entry_id, ticket)


@router.head("/entries/{entry_id}/raw")
async def head_raw_file(request: Request, room_id: str, entry_id: str, ticket: str | None = None) -> Response:
    """Return full raw download headers, ignoring Range."""
    return await _raw_file(request, room_id, entry_id, ticket)


@asynccontextmanager
async def room_files_maintenance(get_runtime_paths: Callable[[], RuntimePaths]) -> AsyncIterator[None]:
    """Start hourly trash maintenance and stop and join its worker at shutdown."""
    stop = asyncio.Event()
    stop_worker = Event()

    async def maintain() -> None:
        with closing(store.OrphanSweep()) as sweep:
            purge = partial(store.purge_expired_trash, stop=stop_worker, sweep=sweep)
            while not stop.is_set():
                try:
                    await file_io(purge, get_runtime_paths().storage_root)
                except (RoomFilesError, HTTPException) as error:
                    logger.warning("Room-file maintenance failed", error_type=type(error).__name__)
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=_MAINTENANCE_SECONDS)

    task = asyncio.create_task(maintain())
    try:
        yield
    finally:
        stop_worker.set()
        stop.set()
        await task
