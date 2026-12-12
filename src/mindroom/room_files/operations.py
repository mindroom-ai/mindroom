"""Transactional operations on live room entries and immutable revisions."""

from __future__ import annotations

import base64
import hashlib
import os
import re
from contextlib import ExitStack
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.room_files import store
from mindroom.room_files.access import require_write_permission
from mindroom.room_files.models import (
    DEFAULT_PAGE_LIMIT,
    MAX_ENTRIES_PER_ROOM,
    MAX_FILE_BYTES,
    MAX_INLINE_BYTES,
    MAX_MIME_TYPE_BYTES,
    MAX_ROOM_BYTES,
    MAX_VERSIONS_PER_FILE,
    EntryNotFoundError,
    FileTooLargeError,
    InvalidContentError,
    InvalidMimeTypeError,
    InvalidMoveError,
    InvalidPathError,
    NameConflictError,
    NotAFileError,
    QuotaExceededError,
    normalize_name,
    split_virtual_path,
)
from mindroom.room_files.tree import (
    VERSION_COLUMNS,
    check_etag,
    check_name_budget,
    open_tree,
    page_cursor,
    page_key,
    version_info,
)

if TYPE_CHECKING:
    import sqlite3
    from pathlib import Path
    from types import EllipsisType

    from mindroom.room_files.models import EntryInfo, RoomAccess, RoomQuotaInfo, VersionInfo
    from mindroom.room_files.tree import Tree

__all__ = [
    "create_file",
    "create_folder",
    "decode_content",
    "get_entry",
    "get_room_quota",
    "list_entries",
    "list_versions",
    "move_entry",
    "open_file_blob",
    "read_file_bytes",
    "resolve_path",
    "restore_version",
    "update_file",
    "write_file_at_path",
]

_MEDIA_NAME = r"[A-Za-z0-9][A-Za-z0-9!#$&.^_+-]{0,126}"
_PARAM_ATOM = r"[A-Za-z0-9!#$%&'*+.^_`|~-]+"
_MEDIA_QUOTED = r'"(?:[\t\x20-\x21\x23-\x5b\x5d-\x7e]|\\[\t\x20-\x7e])*"'
_MEDIA_TYPE = re.compile(
    rf"{_MEDIA_NAME}/{_MEDIA_NAME}(?:[ \t]*;[ \t]*{_PARAM_ATOM}=(?:{_PARAM_ATOM}|{_MEDIA_QUOTED}))*",
)


def get_room_quota(storage_root: Path, room_id: str) -> RoomQuotaInfo:
    """Return limits and retained usage for one room."""
    with open_tree(storage_root, room_id) as tree:
        return tree.quota()


def list_entries(
    storage_root: Path,
    room_id: str,
    *,
    parent_id: str | None = None,
    recursive: bool = False,
    cursor: str | None = None,
    limit: int = DEFAULT_PAGE_LIMIT,
) -> tuple[list[EntryInfo], str | None]:
    """List children (or a depth-first tree), folders first within each folder."""
    after = page_key(cursor, limit, "entries")
    with open_tree(storage_root, room_id) as tree:
        return tree.list_entries(parent_id, recursive=recursive, after=after, limit=limit)


def resolve_path(storage_root: Path, room_id: str, path: str) -> EntryInfo:
    """Resolve a case-insensitive virtual path to live metadata."""
    parts = split_virtual_path(path)
    with open_tree(storage_root, room_id) as tree:
        return tree.info(tree.resolve(parts))


def get_entry(storage_root: Path, room_id: str, entry_id: str) -> EntryInfo:
    """Get a live entry by its room-local ID."""
    with open_tree(storage_root, room_id) as tree:
        return tree.info(tree.entry(entry_id))


def _create(
    tree: Tree,
    access: RoomAccess,
    name: str,
    parent_id: str | None,
    *,
    payload: bytes | None = None,
    mime_type: str | None = None,
) -> sqlite3.Row:
    name, key = normalize_name(name)
    check_name_budget(name, tree.name_budget(tree.folder_path(parent_id)))
    if tree.child(parent_id, key) is not None:
        raise NameConflictError
    quota = tree.quota()
    if quota.entry_count >= MAX_ENTRIES_PER_ROOM:
        msg = "entry_limit_exceeded"
        raise QuotaExceededError(msg)
    blob = None
    if payload is not None:
        blob = _publish(tree, payload, "application/octet-stream" if mime_type is None else mime_type, quota.used_bytes)
    entry_id, now = uuid4().hex, store.timestamp_ms()
    tree.conn.execute(
        """INSERT INTO entries (room_id, entry_id, parent_id, kind, name, name_key, current_version,
                                created_by, created_at, updated_at, updated_by) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            tree.room_id,
            entry_id,
            parent_id,
            "folder" if blob is None else "file",
            name,
            key,
            None if blob is None else 1,
            access.actor_id,
            now,
            now,
            access.actor_id,
        ),
    )
    if blob is not None:
        _insert_version(tree, access, entry_id, 1, blob, now)
    tree.bump(access, now, parent_id)
    return tree.entry(entry_id)


def create_folder(storage_root: Path, access: RoomAccess, *, name: str, parent_id: str | None = None) -> EntryInfo:
    """Create a folder under the requested live parent."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        return tree.info(_create(tree, access, name, parent_id))


def decode_content(content: str, encoding: Literal["utf-8", "base64"]) -> bytes:
    """Decode and check the inline upload limit."""
    try:
        payload = content.encode() if encoding == "utf-8" else base64.b64decode(content, validate=True)
    except ValueError:
        raise InvalidContentError from None
    if len(payload) > MAX_INLINE_BYTES:
        raise FileTooLargeError(inline=True)
    return payload


def _insert_version(
    tree: Tree,
    access: RoomAccess,
    entry_id: str,
    number: int,
    blob: tuple[str, int, str],
    now: int,
    *,
    restored_from: int | None = None,
) -> None:
    tree.conn.execute(
        f"INSERT INTO versions (room_id, entry_id, {VERSION_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",  # noqa: S608 - fixed SQL; all caller values are bound
        (tree.room_id, entry_id, number, *blob, access.actor_id, now, restored_from),
    )


def _validate_mime_type(mime_type: str) -> None:
    # The syntax is ASCII-only, so valid input has one UTF-8 byte per character.
    if len(mime_type) > MAX_MIME_TYPE_BYTES or not _MEDIA_TYPE.fullmatch(mime_type):
        raise InvalidMimeTypeError


def _publish(tree: Tree, payload: bytes, mime_type: str, used_bytes: int) -> tuple[str, int, str]:
    size = len(payload)
    if size > MAX_FILE_BYTES:
        raise FileTooLargeError
    if used_bytes + size > MAX_ROOM_BYTES:
        msg = "room_quota_exceeded"
        raise QuotaExceededError(msg)
    _validate_mime_type(mime_type)
    digest = hashlib.sha256(payload).hexdigest()
    store.publish_blob(tree.root, digest, payload)
    return digest, size, mime_type


def create_file(
    storage_root: Path,
    access: RoomAccess,
    *,
    name: str,
    content_bytes: bytes,
    mime_type: str | None = None,
    parent_id: str | None = None,
) -> EntryInfo:
    """Create a file with its initial immutable revision."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        return tree.info(_create(tree, access, name, parent_id, payload=content_bytes, mime_type=mime_type))


def _append(
    tree: Tree,
    access: RoomAccess,
    row: sqlite3.Row,
    *,
    expected_etag: str | None,
    payload: bytes | None = None,
    mime_type: str | None = None,
    restore_version_number: int | None = None,
) -> EntryInfo:
    if row["kind"] != "file":
        raise NotAFileError
    check_etag(row, expected_etag)
    restored = None if restore_version_number is None else tree.version(row, restore_version_number)
    current = row["current_version"]
    if current >= MAX_VERSIONS_PER_FILE:
        msg = "version_limit_exceeded"
        raise QuotaExceededError(msg)
    used_bytes = tree.quota().used_bytes
    if restored is None:
        assert payload is not None
        blob = _publish(tree, payload, tree.version(row).mime_type if mime_type is None else mime_type, used_bytes)
    else:
        if used_bytes + restored.size_bytes > MAX_ROOM_BYTES:
            msg = "room_quota_exceeded"
            raise QuotaExceededError(msg)
        _validate_mime_type(restored.mime_type)
        blob = (restored.sha256, restored.size_bytes, restored.mime_type)
    entry_id, now = row["entry_id"], store.timestamp_ms()
    _insert_version(
        tree,
        access,
        entry_id,
        current + 1,
        blob,
        now,
        restored_from=None if restored is None else restored.version_number,
    )
    tree.conn.execute(
        "UPDATE entries SET current_version = ? WHERE room_id = ? AND entry_id = ?",
        (current + 1, tree.room_id, entry_id),
    )
    tree.bump(access, now, entry_id)
    return tree.info(tree.entry(entry_id))


def update_file(
    storage_root: Path,
    access: RoomAccess,
    *,
    entry_id: str,
    expected_etag: str,
    content_bytes: bytes,
    mime_type: str | None = None,
) -> EntryInfo:
    """Append a revision only if the caller saw the current ETag."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        return _append(tree, access, row, expected_etag=expected_etag, payload=content_bytes, mime_type=mime_type)


def write_file_at_path(
    storage_root: Path,
    access: RoomAccess,
    *,
    path: str,
    content_bytes: bytes,
    expected_etag: str | None,
    mime_type: str | None,
    create_parents: bool,
) -> EntryInfo:
    """Write from a virtual path; create missing parents in the same transaction as the file."""
    require_write_permission(access)
    parts = split_virtual_path(path)
    if not parts:
        raise InvalidPathError
    with open_tree(storage_root, access.room_id, write=True) as tree:
        parent_id = None
        for name in parts[:-1]:
            row = tree.child(parent_id, name.casefold())
            if row is None:
                if not create_parents or expected_etag is not None:
                    raise EntryNotFoundError
                row = _create(tree, access, name, parent_id)
            if row["kind"] != "folder":
                raise InvalidPathError(message="The parent entry must be a folder.")
            parent_id = row["entry_id"]
        if (row := tree.child(parent_id, parts[-1].casefold())) is not None:
            return _append(tree, access, row, expected_etag=expected_etag, payload=content_bytes, mime_type=mime_type)
        if expected_etag is not None:
            raise EntryNotFoundError
        return tree.info(_create(tree, access, parts[-1], parent_id, payload=content_bytes, mime_type=mime_type))


def open_file_blob(
    storage_root: Path,
    room_id: str,
    entry_id: str,
    *,
    version_number: int | None = None,
) -> tuple[EntryInfo, VersionInfo, int]:
    """Return a live entry, selected version and open FD (owned by the caller)."""
    with ExitStack() as cleanup:
        with open_tree(storage_root, room_id) as tree:
            row = tree.entry(entry_id)
            version = tree.version(row, version_number)
            info = tree.info(row)
            fd = store.open_blob(storage_root, version.sha256, version.size_bytes)
            cleanup.callback(os.close, fd)
        cleanup.pop_all()
    return info, version, fd


def read_file_bytes(
    storage_root: Path,
    room_id: str,
    entry_id: str,
    *,
    version_number: int | None = None,
    max_bytes: int = MAX_INLINE_BYTES,
) -> tuple[EntryInfo, VersionInfo, bytes]:
    """Read one version as bytes, subject to the caller's size ceiling."""
    info, version, fd = open_file_blob(storage_root, room_id, entry_id, version_number=version_number)
    try:
        with os.fdopen(fd, "rb") as file:
            if version.size_bytes > max_bytes:
                raise FileTooLargeError(inline=max_bytes <= MAX_INLINE_BYTES)
            content = file.read(version.size_bytes)
    except OSError as error:
        raise store.storage_unavailable() from error
    if len(content) != version.size_bytes:
        raise store.storage_unavailable()
    return info, version, content


def move_entry(
    storage_root: Path,
    access: RoomAccess,
    *,
    entry_id: str,
    expected_etag: str,
    new_name: str | None = None,
    new_parent_id: str | None | EllipsisType = ...,
) -> EntryInfo:
    """Move or rename a live entry without losing the subtree or changing its versions."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        check_etag(row, expected_etag)
        parent_id = row["parent_id"] if new_parent_id is ... else new_parent_id
        name, key = normalize_name(row["name"] if new_name is None else new_name)
        try:
            parent = tree.folder_path(parent_id)
        except (EntryNotFoundError, InvalidPathError):
            msg = "invalid_move"
            raise InvalidMoveError(msg, "The destination must be a live folder.") from None
        check_name_budget(name, tree.name_budget(parent, entry_id=entry_id, parent_id=parent_id))
        if (other := tree.child(parent_id, key)) is not None and other["entry_id"] != entry_id:
            raise NameConflictError
        if (parent_id, name) != (row["parent_id"], row["name"]):
            tree.conn.execute(
                "UPDATE entries SET parent_id = ?, name = ?, name_key = ? WHERE room_id = ? AND entry_id = ?",
                (parent_id, name, key, tree.room_id, entry_id),
            )
            tree.bump(access, store.timestamp_ms(), entry_id, row["parent_id"], parent_id)
        return tree.info(tree.entry(entry_id))


def list_versions(
    storage_root: Path,
    room_id: str,
    entry_id: str,
    *,
    cursor: str | None = None,
    limit: int = DEFAULT_PAGE_LIMIT,
) -> tuple[list[VersionInfo], str | None]:
    """List immutable versions, newest first."""
    after = page_key(cursor, limit, "versions")
    if after and (not after.isascii() or not after.isdecimal() or len(after) > 18):
        raise InvalidPathError(message="Invalid page cursor.")
    with open_tree(storage_root, room_id) as tree:
        current = tree.entry(entry_id)["current_version"]
        if current is None:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        rows = tree.conn.execute(
            f"""SELECT {VERSION_COLUMNS} FROM versions WHERE room_id = ? AND entry_id = ? AND version_number < ?
                ORDER BY version_number DESC LIMIT ?""",  # noqa: S608 - fixed SQL; all caller values are bound
            (room_id, entry_id, int(after) if after else current + 1, limit + 1),
        ).fetchall()
        next_cursor = page_cursor("versions", rows[limit - 1][0]) if len(rows) > limit else None
        return [version_info(row) for row in rows[:limit]], next_cursor


def restore_version(
    storage_root: Path,
    access: RoomAccess,
    *,
    entry_id: str,
    version_number: int,
    expected_etag: str,
) -> EntryInfo:
    """Append a new revision referring to a prior revision's bytes."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        return _append(tree, access, row, expected_etag=expected_etag, restore_version_number=version_number)
