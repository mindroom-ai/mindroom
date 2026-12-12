"""Native tools for the effective requester's current room files."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING

import nio

from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.matrix.joined_members import read_joined_members
from mindroom.requester_identity import equivalent_requester_ids, is_access_checked_requester_id
from mindroom.room_files import operations, trash
from mindroom.room_files.access import authorize_room_access, encryption_state_unavailable
from mindroom.room_files.models import (
    DEFAULT_PAGE_LIMIT,
    MAX_FILE_BYTES,
    InvalidPathError,
    RoomAccess,
    RoomAccessForbiddenError,
    RoomAccessUnavailableError,
    RoomFilesError,
    split_virtual_path,
    utf8_text,
)
from mindroom.tool_system.authoring import Toolkit, tool

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["RoomFilesTools"]

_READ_TIMEOUT_SECONDS = 20
_MAX_TEXT_CHARS = 65_536
_payload = partial(custom_tool_payload, "room_files")


def _membership_unavailable() -> RoomAccessUnavailableError:
    return RoomAccessUnavailableError("room_access_unavailable", "The room or its membership is unavailable.")


async def _authorize(context: ToolRuntimeContext, *, write: bool) -> RoomAccess:
    room_id, client, requester = context.room_id, context.client, context.requester_id
    if not room_id or client is None:
        raise _membership_unavailable()
    config = context.current_config
    if not requester or not is_access_checked_requester_id(requester, config, context.runtime_paths):
        msg = "not_joined"
        raise RoomAccessForbiddenError(msg, "An access-checked requester is required to use room files.")
    try:
        async with asyncio.timeout(_READ_TIMEOUT_SECONDS):
            response = await read_joined_members(client, room_id)
    except Exception:
        raise _membership_unavailable() from None
    if not isinstance(response, nio.JoinedMembersResponse) or response.room_id != room_id:
        raise _membership_unavailable()
    members = {member.user_id: member for member in response.members}
    actor = requester
    if requester not in members:
        equivalents = equivalent_requester_ids(requester, config, context.runtime_paths)
        actor = min(equivalents.intersection(members), default=requester)
    try:
        async with asyncio.timeout(_READ_TIMEOUT_SECONDS):
            state = await client.room_get_state(room_id)
    except Exception:
        raise encryption_state_unavailable() from None
    return authorize_room_access(room_id, actor, members, state, require_write=write)


async def _run(action: Callable[[Path, RoomAccess], dict[str, object]], *, write: bool = False) -> str:
    context = tool_context_or_error(_payload, "Room Files", code="room_access_unavailable")
    if isinstance(context, str):
        return context
    try:
        access = await _authorize(context, write=write)
        fields = await asyncio.to_thread(action, context.runtime_paths.storage_root, access)
    except RoomFilesError as error:
        return _payload("error", code=error.code, message=error.message, **error.extra)
    return _payload("ok", **fields)


class RoomFilesTools(Toolkit):
    """Read and manage the current room's versioned files."""

    name = "room_files"
    offer_background_after = False
    offer_output_path = False
    allow_output_files = False

    def __init__(self) -> None:
        super().__init__(
            tools=[
                self.list_room_files,
                self.read_room_file,
                self.write_room_file,
                self.move_room_file,
                self.delete_room_file,
                self.list_room_file_versions,
                self.restore_room_file_version,
            ],
        )

    @tool(read_only=True)
    async def list_room_files(
        self,
        path: str = "",
        recursive: bool = False,
        limit: int = DEFAULT_PAGE_LIMIT,
        cursor: str | None = None,
    ) -> str:
        """List a virtual folder (empty path for the room root); pass next_cursor to continue."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            parent = operations.resolve_path(root, access.room_id, path).entry_id if path else None
            entries, next_cursor = operations.list_entries(
                root,
                access.room_id,
                parent_id=parent,
                recursive=recursive,
                cursor=cursor,
                limit=limit,
            )
            return {"entries": [asdict(entry) for entry in entries], "next_cursor": next_cursor}

        return await _run(action)

    @tool(read_only=True)
    async def read_room_file(
        self,
        path: str,
        version_number: int | None = None,
        max_chars: int = _MAX_TEXT_CHARS,
    ) -> str:
        """Read UTF-8 text (up to max_chars) or get metadata for a binary file, optionally at an older version."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            target = operations.resolve_path(root, access.room_id, path)
            entry, version, data = operations.read_file_bytes(
                root,
                access.room_id,
                target.entry_id,
                version_number=version_number,
                max_bytes=MAX_FILE_BYTES,
            )
            fields = {**asdict(version), "etag": entry.etag, "path": entry.path}
            text = utf8_text(data)
            if text is None:
                return {**fields, "encoding": "binary"}
            limit = min(max(0, max_chars), _MAX_TEXT_CHARS)
            return {**fields, "encoding": "utf-8", "content": text[:limit], "truncated": len(text) > limit}

        return await _run(action)

    @tool
    async def write_room_file(
        self,
        path: str,
        content: str,
        expected_etag: str | None = None,
        mime_type: str | None = None,
        create_parents: bool = True,
    ) -> str:
        """Write UTF-8 text to a virtual path. Replacing an existing file requires its current etag."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            entry = operations.write_file_at_path(
                root,
                access,
                path=path,
                content_bytes=operations.decode_content(content, "utf-8"),
                expected_etag=expected_etag,
                mime_type=mime_type,
                create_parents=create_parents,
            )
            return {"entry": asdict(entry)}

        return await _run(action, write=True)

    @tool
    async def move_room_file(self, path: str, to: str, expected_etag: str) -> str:
        """Move or rename a file or folder to a new virtual path, using its current etag."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            entry = operations.resolve_path(root, access.room_id, path)
            target = split_virtual_path(to)
            if not target:
                raise InvalidPathError
            parent_id = (
                operations.resolve_path(root, access.room_id, "/".join(target[:-1])).entry_id
                if len(target) > 1
                else None
            )
            moved = operations.move_entry(
                root,
                access,
                entry_id=entry.entry_id,
                expected_etag=expected_etag,
                new_name=target[-1],
                new_parent_id=parent_id,
            )
            return {"entry": asdict(moved)}

        return await _run(action, write=True)

    @tool
    async def delete_room_file(self, path: str, expected_etag: str) -> str:
        """Send a file or folder to the room's 30-day trash using its current etag."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            entry = operations.resolve_path(root, access.room_id, path)
            return {
                "entry": asdict(
                    trash.trash_entry(root, access, entry_id=entry.entry_id, expected_etag=expected_etag),
                ),
            }

        return await _run(action, write=True)

    @tool(read_only=True)
    async def list_room_file_versions(self, path: str, limit: int = 20, cursor: str | None = None) -> str:
        """List older versions of a file, newest first; pass next_cursor to continue."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            entry = operations.resolve_path(root, access.room_id, path)
            versions, next_cursor = operations.list_versions(
                root,
                access.room_id,
                entry.entry_id,
                cursor=cursor,
                limit=limit,
            )
            return {
                "versions": [asdict(version) for version in versions],
                "next_cursor": next_cursor,
                "etag": entry.etag,
            }

        return await _run(action)

    @tool
    async def restore_room_file_version(self, path: str, version_number: int, expected_etag: str) -> str:
        """Copy a previous version to a new revision using the file's current etag."""

        def action(root: Path, access: RoomAccess) -> dict[str, object]:
            entry = operations.resolve_path(root, access.room_id, path)
            updated = operations.restore_version(
                root,
                access,
                entry_id=entry.entry_id,
                version_number=version_number,
                expected_etag=expected_etag,
            )
            return {"entry": asdict(updated)}

        return await _run(action, write=True)
