"""JSON room-file routes and the public room-files router."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, ConfigDict, TypeAdapter

from mindroom.api import room_files_transfer
from mindroom.api.room_files_access import ReadAccess, RoomFileRoute, RoomMembership, WriteAccess, authorize
from mindroom.matrix.http_protocol import MAX_MXC_BODY_BYTES
from mindroom.room_files import maintenance, operations, trash
from mindroom.room_files.models import (
    DEFAULT_PAGE_LIMIT,
    MAX_PAGE_LIMIT,
    TRASH_RETENTION_DAYS,
    EntryInfo,
    RoomEncryptedError,
    RoomQuotaInfo,
    TrashedEntryInfo,
    VersionInfo,
    utf8_text,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager
    from types import EllipsisType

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
    "get_entry",
    "list_entries",
    "list_trash",
    "list_versions",
    "move_entry",
    "purge_trash",
    "read_file",
    "resolve_path",
    "restore_trash",
    "restore_version",
    "room_files_maintenance",
    "room_files_status",
    "router",
    "trash_entry",
    "update_file",
]

router = APIRouter(prefix="/api/rooms/{room_id}/files", tags=["room-files"], route_class=RoomFileRoute)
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


@router.get("/status")
async def room_files_status(request: Request, room_id: str, room: RoomMembership) -> RoomFilesStatus:
    """Report whether files are available and what the caller can do."""
    try:
        context = await authorize(request, room_id, room)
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
    context: ReadAccess,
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
async def resolve_path(context: ReadAccess, path: str) -> EntryInfo:
    """Resolve a room-relative path."""
    return await context.read(operations.resolve_path, path)


@router.post("/folders", status_code=201)
async def create_folder(context: WriteAccess, body: _Folder) -> EntryInfo:
    """Create a folder."""
    return await context.change(operations.create_folder, parent_id=body.parent_id, name=body.name)


@router.post("/entries", status_code=201)
async def create_file(context: WriteAccess, body: _Create) -> EntryInfo:
    """Create a file using inline content."""
    return await context.change(
        operations.create_file,
        parent_id=body.parent_id,
        name=body.name,
        mime_type=body.mime_type,
        content_bytes=operations.decode_content(body.content, body.encoding),
    )


@router.get("/entries/{entry_id}")
async def get_entry(context: ReadAccess, entry_id: str) -> EntryInfo:
    """Return live entry metadata."""
    return await context.read(operations.get_entry, entry_id)


@router.get("/entries/{entry_id}/content", response_model=FileContent)
async def read_file(context: ReadAccess, entry_id: str, version_number: int | None = None) -> Response:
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
async def update_file(context: WriteAccess, entry_id: str, body: _Update) -> EntryInfo:
    """Append an immutable version from inline content."""
    return await context.change(
        operations.update_file,
        entry_id=entry_id,
        expected_etag=body.expected_etag,
        mime_type=body.mime_type,
        content_bytes=operations.decode_content(body.content, body.encoding),
    )


@router.patch("/entries/{entry_id}")
async def move_entry(context: WriteAccess, entry_id: str, body: _Move) -> EntryInfo:
    """Move or rename a file or folder."""
    return await context.change(
        operations.move_entry,
        entry_id=entry_id,
        expected_etag=body.expected_etag,
        new_name=body.name,
        new_parent_id=body.destination,
    )


@router.delete("/entries/{entry_id}")
async def trash_entry(context: WriteAccess, entry_id: str, expected_etag: str) -> TrashedEntryInfo:
    """Send an entry and its children to trash."""
    return await context.change(trash.trash_entry, entry_id=entry_id, expected_etag=expected_etag)


@router.get("/entries/{entry_id}/versions")
async def list_versions(
    context: ReadAccess,
    entry_id: str,
    cursor: str | None = None,
    limit: _Limit = DEFAULT_PAGE_LIMIT,
) -> VersionPage:
    """Page through an entry's version history."""
    return VersionPage(*await context.read(operations.list_versions, entry_id, cursor=cursor, limit=limit))


@router.post("/entries/{entry_id}/versions/{version_number}/restore")
async def restore_version(context: WriteAccess, entry_id: str, version_number: int, body: _Expected) -> EntryInfo:
    """Copy a previous revision into a new version."""
    return await context.change(
        operations.restore_version,
        entry_id=entry_id,
        version_number=version_number,
        expected_etag=body.expected_etag,
    )


@router.get("/trash")
async def list_trash(context: ReadAccess, cursor: str | None = None, limit: _Limit = DEFAULT_PAGE_LIMIT) -> TrashPage:
    """Page through the room's trash roots."""
    return TrashPage(*await context.change(trash.list_trash, cursor=cursor, limit=limit))


@router.post("/trash/{entry_id}/restore")
async def restore_trash(context: WriteAccess, entry_id: str, body: _Restore) -> EntryInfo:
    """Restore a trash root to its original or an explicit destination."""
    return await context.change(
        trash.restore_trash,
        entry_id=entry_id,
        expected_etag=body.expected_etag,
        parent_id=body.destination,
        name=body.name,
        on_conflict=body.on_conflict,
    )


@router.delete("/trash/{entry_id}", status_code=204)
async def purge_trash(context: ReadAccess, entry_id: str, expected_etag: str) -> None:
    """Permanently purge one trash root if the caller owns it or moderates the room."""
    await context.change(trash.purge_trash, entry_id=entry_id, expected_etag=expected_etag)


router.include_router(room_files_transfer.router)

DIRECT_HTTP_ONLY_ENDPOINTS: frozenset[object] = frozenset(
    {
        room_files_transfer.upload_file,
        room_files_transfer.upload_file_version,
        room_files_transfer.create_raw_ticket,
        room_files_transfer.read_raw_file,
        room_files_transfer.head_raw_file,
    },
)


def room_files_maintenance(get_runtime_paths: Callable[[], RuntimePaths]) -> AbstractAsyncContextManager[None]:
    """Provide the room-file maintenance lifecycle to the API app."""
    return maintenance.room_files_maintenance(get_runtime_paths)
