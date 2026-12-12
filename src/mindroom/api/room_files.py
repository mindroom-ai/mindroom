"""Room-scoped versioned files, including ticketed immutable downloads."""

from __future__ import annotations

import asyncio
import base64
import hmac
import os
import secrets
from contextlib import asynccontextmanager, closing, suppress
from dataclasses import dataclass
from functools import partial
from threading import Event
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, TypeAdapter
from starlette.requests import ClientDisconnect

from mindroom.api.client_sessions import presented_session
from mindroom.api.config_lifecycle import bind_current_request_snapshot
from mindroom.api.room_reads import read_in_room
from mindroom.api.workspace_files import RawResponse, RawTicket, file_io
from mindroom.bounded_bytes import ByteLimitExceededError, collect_bounded_bytes
from mindroom.logging_config import get_logger
from mindroom.matrix.http_protocol import MAX_MXC_BODY_BYTES
from mindroom.plugin_http import ClientUser, RoomReader, require_room_reader, stream_room_reader
from mindroom.room_files import operations, store
from mindroom.room_files.access import authorize_room_access, encryption_state_unavailable, require_write_permission
from mindroom.room_files.models import (
    DEFAULT_PAGE_LIMIT,
    MAX_FILE_BYTES,
    MAX_PAGE_LIMIT,
    TRASH_RETENTION_DAYS,
    EntryInfo,
    FileTooLargeError,
    RoomAccess,
    RoomAccessForbiddenError,
    RoomAccessUnavailableError,
    RoomEncryptedError,
    RoomFilesError,
    RoomQuotaInfo,
    TrashedEntryInfo,
    VersionInfo,
    utf8_text,
)
from mindroom.workspace_files import raw

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
    from pathlib import Path
    from types import EllipsisType
    from typing import Any

    from starlette.types import Receive, Scope, Send

    from mindroom.constants import RuntimePaths

__all__ = [
    "DIRECT_HTTP_ONLY_ENDPOINTS",
    "EntryPage",
    "FileContent",
    "RoomFilesStatus",
    "TrashPage",
    "VersionPage",
    "create_file",
    "create_folder",
    "create_raw_ticket",
    "get_entry",
    "head_raw_file",
    "list_entries",
    "list_trash",
    "list_versions",
    "move_entry",
    "purge_trash",
    "read_file",
    "read_raw_file",
    "resolve_path",
    "restore_trash",
    "restore_version",
    "room_files_maintenance",
    "room_files_status",
    "router",
    "trash_entry",
    "update_file",
    "upload_file",
    "upload_file_version",
]

_RAW_TICKET_KEY = secrets.token_bytes(32)
_TICKET_SCOPE = "room-files:v1"
_RECHECK_SECONDS = 15
_MAINTENANCE_SECONDS = 3600
logger = get_logger(__name__)


class _RoomFileRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handle(request: Request) -> Response:
            try:
                return await handler(request)
            except RoomFilesError as error:
                return _error_response(error)
            except HTTPException as error:
                if not self.path.endswith("/raw") and (failure := _membership_error(error)) is not None:
                    return _error_response(failure)
                raise

        return handle


def _error_response(error: RoomFilesError) -> JSONResponse:
    return JSONResponse({"detail": error.message, "code": error.code, **error.extra}, error.status_code)


def _membership_error(error: HTTPException) -> RoomFilesError | None:
    if error.status_code == 403:
        return RoomAccessForbiddenError("not_joined", "You are not joined to this room.")
    if error.status_code == 503:
        return RoomAccessUnavailableError("room_access_unavailable", "Room membership is unavailable.")
    return None


router = APIRouter(prefix="/api/rooms/{room_id}/files", tags=["room-files"], route_class=_RoomFileRoute)
_Room = Annotated[RoomReader, Depends(require_room_reader)]
_Limit = Annotated[int, Query(ge=1, le=MAX_PAGE_LIMIT)]


@dataclass(frozen=True, slots=True)
class RoomFilesStatus:
    """Whether files are enabled, the actor's permissions, and retained usage."""

    enabled: bool
    reason: Literal["encrypted_room"] | None
    can_write: bool  # noqa: F841, RUF100 - serialized by FastAPI
    can_moderate: bool  # noqa: F841, RUF100 - serialized by FastAPI
    quota: RoomQuotaInfo | None
    trash_retention_days: int  # noqa: F841, RUF100 - serialized by FastAPI


@dataclass(frozen=True, slots=True)
class EntryPage:
    """A page of files and folders."""

    entries: list[EntryInfo]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class VersionPage:
    """A page of immutable file versions."""

    versions: list[VersionInfo]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class TrashPage:
    """A page of detached trash roots."""

    entries: list[TrashedEntryInfo]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class FileContent:
    """An inline file revision with its metadata and lossless encoding."""

    entry: EntryInfo
    version: VersionInfo
    content: str
    encoding: Literal["utf-8", "base64"]


_FILE_CONTENT_JSON = TypeAdapter(FileContent)


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Folder(_Body):
    name: str
    parent_id: str | None = None


class _Content(_Body):
    content: str
    encoding: Literal["utf-8", "base64"] = "utf-8"
    mime_type: str | None = None


class _Expected(_Body):
    expected_etag: str


class _Create(_Folder, _Content):
    pass


class _Update(_Expected, _Content):
    pass


class _Move(_Expected):
    parent_id: str | None = None
    name: str | None = None

    @property
    def destination(self) -> str | None | EllipsisType:
        return self.parent_id if "parent_id" in self.model_fields_set else ...


class _Restore(_Move):
    on_conflict: Literal["fail", "rename"] = "fail"


class _SelectVersion(_Body):
    version_number: int | None = None


@dataclass(frozen=True, slots=True)
class _Authorized:
    root: Path
    access: RoomAccess

    async def read[T](self, func: Callable[..., T], *args: object, **kwargs: object) -> T:
        return await asyncio.to_thread(func, self.root, self.access.room_id, *args, **kwargs)

    async def change[T](self, func: Callable[..., T], **kwargs: object) -> T:
        return await asyncio.to_thread(func, self.root, self.access, **kwargs)


async def _authorize(request: Request, room_id: str, room: _Room) -> _Authorized:
    root = bind_current_request_snapshot(request).runtime_paths.storage_root
    try:
        state = await read_in_room(
            request.app,
            room_id,
            lambda client: client.room_get_state(room_id),
            "Room encryption state is unavailable.",
        )
    except HTTPException:
        raise encryption_state_unavailable() from None
    return _Authorized(root, authorize_room_access(room_id, room.user.user_id, room.members, state))


_Access = Annotated[_Authorized, Depends(_authorize)]


def _require_write(context: _Access) -> _Authorized:
    require_write_permission(context.access)
    return context


_Write = Annotated[_Authorized, Depends(_require_write)]


@router.get("/status")
async def room_files_status(request: Request, room_id: str, room: _Room) -> RoomFilesStatus:
    """Report whether files are available and what the caller can do."""
    try:
        context = await _authorize(request, room_id, room)
    except RoomEncryptedError:
        return RoomFilesStatus(
            enabled=False,
            reason="encrypted_room",
            can_write=False,
            can_moderate=False,
            quota=None,
            trash_retention_days=TRASH_RETENTION_DAYS,
        )
    quota = await context.read(operations.get_room_quota)
    return RoomFilesStatus(
        enabled=True,
        reason=None,
        can_write=context.access.may_write,
        can_moderate=context.access.is_moderator,
        quota=quota,
        trash_retention_days=TRASH_RETENTION_DAYS,
    )


@router.get("")
async def list_entries(
    context: _Access,
    parent_id: str | None = None,
    recursive: bool = False,
    cursor: str | None = None,
    limit: _Limit = DEFAULT_PAGE_LIMIT,
) -> EntryPage:
    """Page through a folder or the live tree."""
    return EntryPage(
        *await context.read(
            operations.list_entries,
            parent_id=parent_id,
            recursive=recursive,
            cursor=cursor,
            limit=limit,
        ),
    )


@router.get("/resolve")
async def resolve_path(context: _Access, path: str) -> EntryInfo:
    """Resolve a room-relative path."""
    return await context.read(operations.resolve_path, path)


@router.post("/folders", status_code=201)
async def create_folder(context: _Write, body: _Folder) -> EntryInfo:
    """Create a folder."""
    return await context.change(operations.create_folder, parent_id=body.parent_id, name=body.name)


@router.post("/entries", status_code=201)
async def create_file(context: _Write, body: _Create) -> EntryInfo:
    """Create a file using inline content."""
    return await context.change(
        operations.create_file,
        parent_id=body.parent_id,
        name=body.name,
        mime_type=body.mime_type,
        content_bytes=operations.decode_content(body.content, body.encoding),
    )


@router.get("/entries/{entry_id}")
async def get_entry(context: _Access, entry_id: str) -> EntryInfo:
    """Return live entry metadata."""
    return await context.read(operations.get_entry, entry_id)


@router.get("/entries/{entry_id}/content", response_model=FileContent)
async def read_file(context: _Access, entry_id: str, version_number: int | None = None) -> Response:
    """Read one version inline, using base64 for binary or oversized JSON text."""
    entry, version, data = await context.read(operations.read_file_bytes, entry_id, version_number=version_number)
    text = utf8_text(data)
    if text is not None:
        body = _FILE_CONTENT_JSON.dump_json(FileContent(entry, version, text, "utf-8"))
        # Control characters can make JSON text larger than the Matrix HTTP response cap.
        if len(body) <= MAX_MXC_BODY_BYTES:
            return Response(body, media_type="application/json")
    body = _FILE_CONTENT_JSON.dump_json(FileContent(entry, version, base64.b64encode(data).decode(), "base64"))
    return Response(body, media_type="application/json")


@router.put("/entries/{entry_id}/content")
async def update_file(context: _Write, entry_id: str, body: _Update) -> EntryInfo:
    """Append an immutable version from inline content."""
    return await context.change(
        operations.update_file,
        entry_id=entry_id,
        expected_etag=body.expected_etag,
        mime_type=body.mime_type,
        content_bytes=operations.decode_content(body.content, body.encoding),
    )


@router.patch("/entries/{entry_id}")
async def move_entry(context: _Write, entry_id: str, body: _Move) -> EntryInfo:
    """Move or rename a file or folder."""
    return await context.change(
        operations.move_entry,
        entry_id=entry_id,
        expected_etag=body.expected_etag,
        new_name=body.name,
        new_parent_id=body.destination,
    )


@router.delete("/entries/{entry_id}")
async def trash_entry(context: _Write, entry_id: str, expected_etag: str) -> TrashedEntryInfo:
    """Send an entry and its children to trash."""
    return await context.change(operations.trash_entry, entry_id=entry_id, expected_etag=expected_etag)


@router.get("/entries/{entry_id}/versions")
async def list_versions(
    context: _Access,
    entry_id: str,
    cursor: str | None = None,
    limit: _Limit = DEFAULT_PAGE_LIMIT,
) -> VersionPage:
    """Page through an entry's version history."""
    return VersionPage(*await context.read(operations.list_versions, entry_id, cursor=cursor, limit=limit))


@router.post("/entries/{entry_id}/versions/{version_number}/restore")
async def restore_version(context: _Write, entry_id: str, version_number: int, body: _Expected) -> EntryInfo:
    """Copy a previous revision into a new version."""
    return await context.change(
        operations.restore_version,
        entry_id=entry_id,
        version_number=version_number,
        expected_etag=body.expected_etag,
    )


@router.get("/trash")
async def list_trash(context: _Access, cursor: str | None = None, limit: _Limit = DEFAULT_PAGE_LIMIT) -> TrashPage:
    """Page through the room's trash roots."""
    return TrashPage(*await context.change(operations.list_trash, cursor=cursor, limit=limit))


@router.post("/trash/{entry_id}/restore")
async def restore_trash(context: _Write, entry_id: str, body: _Restore) -> EntryInfo:
    """Restore a trash root to its original or an explicit destination."""
    return await context.change(
        operations.restore_trash,
        entry_id=entry_id,
        expected_etag=body.expected_etag,
        parent_id=body.destination,
        name=body.name,
        on_conflict=body.on_conflict,
    )


@router.delete("/trash/{entry_id}", status_code=204)
async def purge_trash(context: _Access, entry_id: str, expected_etag: str) -> None:
    """Permanently purge one trash root if the caller owns it or moderates the room."""
    await context.change(operations.purge_trash, entry_id=entry_id, expected_etag=expected_etag)


async def _refresh(request: Request, user: ClientUser, room_id: str) -> _Authorized:
    try:
        # Rebinds the request snapshot, rejecting runtime changes, before reading live membership.
        room = await stream_room_reader(request, user, room_id)
    except HTTPException as error:
        if (failure := _membership_error(error)) is not None:
            raise failure from None
        raise
    return await _authorize(request, room_id, room)


async def _upload(request: Request, context: _Authorized) -> tuple[_Authorized, bytes]:
    try:
        payload = await collect_bounded_bytes(request.stream(), max_bytes=MAX_FILE_BYTES)
    except ByteLimitExceededError:
        raise FileTooLargeError from None
    except HTTPException as error:
        if error.status_code == 413:
            raise FileTooLargeError from None
        raise
    checked = await _refresh(request, ClientUser(context.access.actor_id), context.access.room_id)
    require_write_permission(checked.access)
    # These routes are direct-HTTP-only, and the bearer may have ended during the upload or Matrix read.
    presented_session(request)
    return checked, payload


@router.post("/upload", status_code=201)
async def upload_file(
    request: Request,
    context: _Write,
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
    context: _Write,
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
    context: _Authorized,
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
    context: _Access,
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

    async def checked() -> _Authorized:
        context = await _refresh(request, user, room_id)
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


DIRECT_HTTP_ONLY_ENDPOINTS: frozenset[object] = frozenset(
    {
        upload_file,
        upload_file_version,
        create_raw_ticket,
        read_raw_file,
        head_raw_file,
    },
)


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
