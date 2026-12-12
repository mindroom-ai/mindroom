"""Transactional operations on a room's virtual tree and immutable revisions."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.room_files import store
from mindroom.room_files.access import require_purge_permission, require_write_permission
from mindroom.room_files.models import (
    DEFAULT_PAGE_LIMIT,
    MAX_ENTRIES_PER_ROOM,
    MAX_FILE_BYTES,
    MAX_INLINE_BYTES,
    MAX_MIME_TYPE_BYTES,
    MAX_NAME_BYTES,
    MAX_PAGE_LIMIT,
    MAX_PATH_BYTES,
    MAX_ROOM_BYTES,
    MAX_TREE_DEPTH,
    MAX_VERSIONS_PER_FILE,
    EntryInfo,
    EntryNotFoundError,
    FileTooLargeError,
    InvalidContentError,
    InvalidMimeTypeError,
    InvalidMoveError,
    InvalidPathError,
    NameConflictError,
    QuotaExceededError,
    RoomAccess,
    RoomAccessForbiddenError,
    RoomQuotaInfo,
    StaleEtagError,
    TrashedEntryInfo,
    VersionInfo,
    normalize_name,
    split_virtual_path,
)
from mindroom.sqlite_utils import begun

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator
    from pathlib import Path
    from types import EllipsisType

__all__ = [
    "create_file",
    "create_folder",
    "decode_content",
    "get_entry",
    "get_room_quota",
    "list_entries",
    "list_trash",
    "list_versions",
    "move_entry",
    "open_file_blob",
    "purge_trash",
    "read_file_bytes",
    "resolve_path",
    "restore_trash",
    "restore_version",
    "trash_entry",
    "update_file",
    "write_file_at_path",
]

_UNSET = ...
_MEDIA_NAME = r"[A-Za-z0-9][A-Za-z0-9!#$&.^_+-]{0,126}"
_PARAM_ATOM = r"[A-Za-z0-9!#$%&'*+.^_`|~-]+"
_MEDIA_QUOTED = r'"(?:[\t\x20-\x21\x23-\x5b\x5d-\x7e]|\\[\t\x20-\x7e])*"'
_MEDIA_TYPE = re.compile(
    rf"{_MEDIA_NAME}/{_MEDIA_NAME}(?:[ \t]*;[ \t]*{_PARAM_ATOM}=(?:{_PARAM_ATOM}|{_MEDIA_QUOTED}))*",
)
_SUBTREE = """
WITH RECURSIVE subtree(entry_id, suffix, depth) AS (
    SELECT :entry_id, '', 0
    UNION ALL
    SELECT e.entry_id, subtree.suffix || '/' || e.name, subtree.depth + 1 FROM subtree
    JOIN entries AS e ON e.room_id = :room_id AND e.parent_id = subtree.entry_id
)
"""


def _etag(row: sqlite3.Row) -> str:
    return f"{row['entry_id']}.{row['generation']}"


def _check_etag(row: sqlite3.Row, expected: str | None) -> None:
    if expected != (current := _etag(row)):
        raise StaleEtagError(current, row["current_version"])


def _version_info(row: sqlite3.Row) -> VersionInfo:
    return VersionInfo(
        version_number=row["version_number"],
        sha256=row["sha256"],
        size_bytes=row["size_bytes"],
        mime_type=row["mime_type"],
        actor_id=row["actor_id"],
        created_at=store.iso_time(row["created_at"]),
        restored_from_version=row["restored_from_version"],
    )


def _before_page(cursor: str | None, limit: int, kind: str) -> str:
    if not 1 <= limit <= MAX_PAGE_LIMIT:
        raise InvalidPathError(message=f"Page limit must be between 1 and {MAX_PAGE_LIMIT}.")
    if cursor is None:
        return ""
    if len(cursor) > 12_000:
        raise InvalidPathError(message="Invalid page cursor.")
    try:
        decoded = base64.b64decode(cursor, altchars=b"-_", validate=True).decode()
    except ValueError:
        raise InvalidPathError(message="Invalid page cursor.") from None
    prefix, _, key = decoded.partition(":")
    if prefix != kind or not key or len(key) > 8192 or "\0" in key:
        raise InvalidPathError(message="Invalid page cursor.")
    return key


def _cursor(kind: str, key: str | int) -> str:
    return base64.urlsafe_b64encode(f"{kind}:{key}".encode()).decode()


@dataclass(frozen=True, slots=True)
class _Tree:
    root: Path
    conn: sqlite3.Connection
    room_id: str

    def entry(self, entry_id: str, *, trash: bool = False) -> sqlite3.Row:
        not_found = "trash_not_found" if trash else "entry_not_found"
        if not entry_id.isascii():
            raise EntryNotFoundError(not_found)
        if trash:
            row = self.conn.execute(
                "SELECT * FROM entries WHERE room_id = ? AND entry_id = ? AND entry_id = trash_root_id AND parent_id IS NULL",
                (self.room_id, entry_id),
            ).fetchone()
        else:
            row = self.conn.execute(
                "SELECT * FROM entries WHERE room_id = ? AND entry_id = ? AND trashed_at IS NULL",
                (self.room_id, entry_id),
            ).fetchone()
        if row is None:
            raise EntryNotFoundError(not_found)
        return row

    def child(self, parent_id: str | None, name_key: str) -> sqlite3.Row | None:
        return self.conn.execute(
            """SELECT * FROM entries WHERE room_id = ? AND COALESCE(parent_id, '') = ?
               AND name_key = ? AND trashed_at IS NULL""",
            (self.room_id, parent_id or "", name_key),
        ).fetchone()

    def path(self, row: sqlite3.Row) -> str:
        if row["parent_id"] is None:
            return row["name"]
        return self.conn.execute(
            """WITH RECURSIVE path(parent_id, name) AS (
                   SELECT ?, ? UNION ALL
                   SELECT e.parent_id, e.name || '/' || path.name FROM path
                   JOIN entries AS e ON e.room_id = ? AND e.entry_id = path.parent_id
               ) SELECT name FROM path WHERE parent_id IS NULL""",
            (row["parent_id"], row["name"], self.room_id),
        ).fetchone()[0]

    def folder_path(self, entry_id: str | None) -> str:
        if entry_id is None:
            return ""
        row = self.entry(entry_id)
        if row["kind"] != "folder":
            raise InvalidPathError(message="The parent entry must be a folder.")
        return self.path(row)

    def version(self, row: sqlite3.Row, number: int | None = None) -> VersionInfo:
        current = row["current_version"]
        if current is None:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        number = current if number is None else number
        if not 1 <= number <= current:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        version = self.conn.execute(
            f"SELECT {_VERSION_COLUMNS} FROM versions WHERE room_id = ? AND entry_id = ? AND version_number = ?",  # noqa: S608 - fixed SQL; all caller values are bound
            (self.room_id, row["entry_id"], number),
        ).fetchone()
        if version is None:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        return _version_info(version)

    def info(self, row: sqlite3.Row, *, path: str | None = None) -> EntryInfo:
        return EntryInfo(
            row["entry_id"],
            row["parent_id"],
            row["kind"],
            row["name"],
            self.path(row) if path is None else path,
            _etag(row),
            row["created_by"],
            store.iso_time(row["created_at"]),
            store.iso_time(row["updated_at"]),
            row["updated_by"],
            self.version(row) if row["current_version"] is not None else None,
        )

    def quota(self) -> RoomQuotaInfo:
        used, count = self.conn.execute(
            """SELECT (SELECT COALESCE(SUM(size_bytes), 0) FROM versions WHERE room_id = :room_id),
                      (SELECT COUNT(*) FROM entries WHERE room_id = :room_id)""",
            {"room_id": self.room_id},
        ).fetchone()
        return RoomQuotaInfo(
            used_bytes=used,
            max_room_bytes=MAX_ROOM_BYTES,
            max_file_bytes=MAX_FILE_BYTES,
            max_inline_bytes=MAX_INLINE_BYTES,
            entry_count=count,
            max_entries=MAX_ENTRIES_PER_ROOM,
        )

    def bump(self, access: RoomAccess, now: int, *entry_ids: str | None) -> None:
        self.conn.executemany(
            "UPDATE entries SET generation = generation + 1, updated_at = ?, updated_by = ? WHERE room_id = ? AND entry_id = ?",
            ((now, access.actor_id, self.room_id, entry_id) for entry_id in set(entry_ids) if entry_id is not None),
        )

    def creators(self, entry_id: str) -> list[str]:
        return [
            r[0]
            for r in self.conn.execute(
                "SELECT DISTINCT created_by FROM entries WHERE room_id = ? AND trash_root_id = ?",
                (self.room_id, entry_id),
            )
        ]

    def trash_info(self, access: RoomAccess, row: sqlite3.Row) -> TrashedEntryInfo:
        entry_id = row["entry_id"]
        count, size = self.conn.execute(
            """SELECT COUNT(*), COALESCE(SUM((SELECT SUM(size_bytes) FROM versions AS v
                                            WHERE v.room_id = e.room_id AND v.entry_id = e.entry_id)), 0)
               FROM entries AS e WHERE room_id = ? AND trash_root_id = ?""",
            (self.room_id, entry_id),
        ).fetchone()
        try:
            require_purge_permission(access, [] if access.is_moderator else self.creators(entry_id))
        except RoomAccessForbiddenError:
            can_purge = False
        else:
            can_purge = True
        return TrashedEntryInfo(
            entry_id=entry_id,
            kind=row["kind"],
            name=row["name"],
            original_path=row["original_path"],
            original_parent_id=row["original_parent_id"],
            etag=_etag(row),
            created_by=row["created_by"],
            created_at=store.iso_time(row["created_at"]),
            updated_at=store.iso_time(row["updated_at"]),
            trashed_at=store.iso_time(row["trashed_at"]),
            trashed_by=row["trashed_by"],
            expires_at=store.iso_time(row["trashed_at"] + store.TRASH_RETENTION_MS),
            current_version=self.version(row) if row["current_version"] is not None else None,
            item_count=count,
            total_bytes=size,
            can_purge=can_purge,
        )


_VERSION_COLUMNS = "version_number, sha256, size_bytes, mime_type, actor_id, created_at, restored_from_version"


@contextmanager
def _tree(storage_root: Path, room_id: str, *, write: bool = False) -> Iterator[_Tree]:
    with store.database(storage_root) as conn, begun(conn, write=write):
        yield _Tree(storage_root, conn, room_id)


def get_room_quota(storage_root: Path, room_id: str) -> RoomQuotaInfo:
    """Return limits and retained usage for one room."""
    with _tree(storage_root, room_id) as tree:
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
    after = _before_page(cursor, limit, "entries")
    with _tree(storage_root, room_id) as tree:
        parent_path = tree.folder_path(parent_id)
        # Hex preserves UTF-8 ordering; '!' makes a shorter sibling key sort before its extensions.
        rows = tree.conn.execute(
            """WITH RECURSIVE walk(entry_id, path, sort_key) AS (
                   SELECT entry_id, :prefix || name, (kind = 'file') || hex(name_key) || '!' || entry_id
                   FROM entries WHERE room_id = :room_id AND parent_id IS :parent_id AND trashed_at IS NULL
                   UNION ALL
                   SELECT e.entry_id, walk.path || '/' || e.name,
                          walk.sort_key || '/' || (e.kind = 'file') || hex(e.name_key) || '!' || e.entry_id
                   FROM walk JOIN entries AS e ON e.room_id = :room_id AND e.parent_id = walk.entry_id
                   WHERE :recursive AND e.trashed_at IS NULL
               ) SELECT e.*, walk.path, walk.sort_key FROM walk
               JOIN entries AS e ON e.room_id = :room_id AND e.entry_id = walk.entry_id
               WHERE walk.sort_key > :after ORDER BY walk.sort_key LIMIT :limit""",
            {
                "room_id": room_id,
                "parent_id": parent_id,
                "prefix": parent_path + "/" if parent_path else "",
                "recursive": recursive,
                "after": after,
                "limit": limit + 1,
            },
        ).fetchall()
        return [tree.info(row, path=row["path"]) for row in rows[:limit]], (
            _cursor("entries", rows[limit - 1]["sort_key"]) if len(rows) > limit else None
        )


def _resolve(tree: _Tree, parts: tuple[str, ...]) -> sqlite3.Row:
    parent_id = None
    row = None
    for name in parts:
        row = tree.child(parent_id, name.casefold())
        if row is None:
            break
        parent_id = row["entry_id"]
    if row is None:
        raise EntryNotFoundError
    return row


def resolve_path(storage_root: Path, room_id: str, path: str) -> EntryInfo:
    """Resolve a case-insensitive virtual path to live metadata."""
    parts = split_virtual_path(path)
    with _tree(storage_root, room_id) as tree:
        return tree.info(_resolve(tree, parts))


def get_entry(storage_root: Path, room_id: str, entry_id: str) -> EntryInfo:
    """Get a live entry by its room-local ID."""
    with _tree(storage_root, room_id) as tree:
        return tree.info(tree.entry(entry_id))


def _name_budget(tree: _Tree, parent: str, *, entry_id: str | None = None, parent_id: str | None = None) -> int:
    depth, size, cycle = (
        (0, 0, 0)
        if entry_id is None
        else tree.conn.execute(
            _SUBTREE + "SELECT MAX(depth), MAX(length(CAST(suffix AS BLOB))), MAX(entry_id IS :parent_id) FROM subtree",  # noqa: S608 - fixed SQL; all caller values are bound
            {"room_id": tree.room_id, "entry_id": entry_id, "parent_id": parent_id},
        ).fetchone()
    )
    if cycle:
        msg = "invalid_move"
        raise InvalidMoveError(msg, "A folder cannot be moved into its own subtree.")
    if (parent.count("/") + 1 if parent else 0) + 1 + depth > MAX_TREE_DEPTH:
        raise InvalidPathError(message="The destination exceeds the room-file tree depth limit.")
    return min(MAX_NAME_BYTES, MAX_PATH_BYTES - size - (len(parent.encode()) + 1 if parent else 0))


def _check_budget(name: str, budget: int) -> None:
    if len(name.encode()) > budget:
        raise InvalidPathError(message="The destination exceeds the room-file path length limit.")


def _create(
    tree: _Tree,
    access: RoomAccess,
    name: str,
    parent_id: str | None,
    *,
    payload: bytes | None = None,
    mime_type: str | None = None,
) -> sqlite3.Row:
    name, key = normalize_name(name)
    _check_budget(name, _name_budget(tree, tree.folder_path(parent_id)))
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
    with _tree(storage_root, access.room_id, write=True) as tree:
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
    tree: _Tree,
    access: RoomAccess,
    entry_id: str,
    number: int,
    blob: tuple[str, int, str],
    now: int,
    *,
    restored_from: int | None = None,
) -> None:
    tree.conn.execute(
        f"INSERT INTO versions (room_id, entry_id, {_VERSION_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",  # noqa: S608 - fixed SQL; all caller values are bound
        (tree.room_id, entry_id, number, *blob, access.actor_id, now, restored_from),
    )


def _validate_mime_type(mime_type: str) -> None:
    # The syntax is ASCII-only, so valid input has one UTF-8 byte per character.
    if len(mime_type) > MAX_MIME_TYPE_BYTES or not _MEDIA_TYPE.fullmatch(mime_type):
        raise InvalidMimeTypeError


def _publish(tree: _Tree, payload: bytes, mime_type: str, used_bytes: int) -> tuple[str, int, str]:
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
    with _tree(storage_root, access.room_id, write=True) as tree:
        return tree.info(_create(tree, access, name, parent_id, payload=content_bytes, mime_type=mime_type))


def _append(
    tree: _Tree,
    access: RoomAccess,
    row: sqlite3.Row,
    *,
    payload: bytes | None = None,
    mime_type: str | None = None,
    restored: VersionInfo | None = None,
) -> EntryInfo:
    current = row["current_version"]
    if current is None:
        msg = "version_not_found"
        raise EntryNotFoundError(msg)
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
    with _tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        _check_etag(row, expected_etag)
        return _append(tree, access, row, payload=content_bytes, mime_type=mime_type)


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
    with _tree(storage_root, access.room_id, write=True) as tree:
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
            _check_etag(row, expected_etag)
            return _append(tree, access, row, payload=content_bytes, mime_type=mime_type)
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
        with _tree(storage_root, room_id) as tree:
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
    new_parent_id: str | None | EllipsisType = _UNSET,
) -> EntryInfo:
    """Move or rename a live entry without losing the subtree or changing its versions."""
    require_write_permission(access)
    with _tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        _check_etag(row, expected_etag)
        parent_id = row["parent_id"] if new_parent_id is _UNSET else new_parent_id
        name, key = normalize_name(row["name"] if new_name is None else new_name)
        try:
            parent = tree.folder_path(parent_id)
        except (EntryNotFoundError, InvalidPathError):
            msg = "invalid_move"
            raise InvalidMoveError(msg, "The destination must be a live folder.") from None
        _check_budget(name, _name_budget(tree, parent, entry_id=entry_id, parent_id=parent_id))
        if (other := tree.child(parent_id, key)) is not None and other["entry_id"] != entry_id:
            raise NameConflictError
        if (parent_id, name) != (row["parent_id"], row["name"]):
            tree.conn.execute(
                "UPDATE entries SET parent_id = ?, name = ?, name_key = ? WHERE room_id = ? AND entry_id = ?",
                (parent_id, name, key, tree.room_id, entry_id),
            )
            tree.bump(access, store.timestamp_ms(), entry_id, row["parent_id"], parent_id)
        return tree.info(tree.entry(entry_id))


def trash_entry(storage_root: Path, access: RoomAccess, *, entry_id: str, expected_etag: str) -> TrashedEntryInfo:
    """Detach the live subtree as one restorable trash root."""
    require_write_permission(access)
    with _tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        _check_etag(row, expected_etag)
        path, now = tree.path(row), store.timestamp_ms()
        tree.conn.execute(
            _SUBTREE  # noqa: S608 - fixed SQL; all caller values are bound
            + """UPDATE entries SET trashed_at = :now, trashed_by = :actor, trash_root_id = :entry_id,
                             updated_at = :now, updated_by = :actor, generation = generation + 1
                          WHERE room_id = :room_id AND entry_id IN (SELECT entry_id FROM subtree)""",
            {"entry_id": entry_id, "room_id": tree.room_id, "now": now, "actor": access.actor_id},
        )
        tree.conn.execute(
            """UPDATE entries SET original_path = ?, original_parent_id = parent_id, parent_id = NULL
               WHERE room_id = ? AND entry_id = ?""",
            (path, tree.room_id, entry_id),
        )
        tree.bump(access, now, row["parent_id"])
        return tree.trash_info(access, tree.entry(entry_id, trash=True))


def list_versions(
    storage_root: Path,
    room_id: str,
    entry_id: str,
    *,
    cursor: str | None = None,
    limit: int = DEFAULT_PAGE_LIMIT,
) -> tuple[list[VersionInfo], str | None]:
    """List immutable versions, newest first."""
    after = _before_page(cursor, limit, "versions")
    if after and (not after.isascii() or not after.isdecimal() or len(after) > 18):
        raise InvalidPathError(message="Invalid page cursor.")
    with _tree(storage_root, room_id) as tree:
        current = tree.entry(entry_id)["current_version"]
        if current is None:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        rows = tree.conn.execute(
            f"""SELECT {_VERSION_COLUMNS} FROM versions WHERE room_id = ? AND entry_id = ? AND version_number < ?
                ORDER BY version_number DESC LIMIT ?""",  # noqa: S608 - fixed SQL; all caller values are bound
            (room_id, entry_id, int(after) if after else current + 1, limit + 1),
        ).fetchall()
        next_cursor = _cursor("versions", rows[limit - 1][0]) if len(rows) > limit else None
        return [_version_info(row) for row in rows[:limit]], next_cursor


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
    with _tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        _check_etag(row, expected_etag)
        old = tree.version(row, version_number)
        return _append(tree, access, row, restored=old)


def list_trash(
    storage_root: Path,
    access: RoomAccess,
    *,
    cursor: str | None = None,
    limit: int = DEFAULT_PAGE_LIMIT,
) -> tuple[list[TrashedEntryInfo], str | None]:
    """List detached trash roots, newest first, with per-subtree purge permissions."""
    after = _before_page(cursor, limit, "trash")
    timestamp, entry_id = None, ""
    if after:
        try:
            timestamp, entry_id = json.loads(after)
        except (ValueError, TypeError, RecursionError):
            raise InvalidPathError(message="Invalid page cursor.") from None
        if (
            type(timestamp) is not int
            or not -(2**63) <= timestamp < 2**63
            or not isinstance(entry_id, str)
            or not entry_id.isascii()
        ):
            raise InvalidPathError(message="Invalid page cursor.")
    with _tree(storage_root, access.room_id) as tree:
        rows = tree.conn.execute(
            """SELECT * FROM entries WHERE room_id = ? AND parent_id IS NULL AND trashed_at IS NOT NULL
               AND (? IS NULL OR (trashed_at, entry_id) < (?, ?)) ORDER BY trashed_at DESC, entry_id DESC LIMIT ?""",
            (tree.room_id, timestamp, timestamp, entry_id, limit + 1),
        ).fetchall()
        results = [tree.trash_info(access, row) for row in rows[:limit]]
        if len(rows) <= limit:
            return results, None
        last = rows[limit - 1]
        return results, _cursor("trash", json.dumps([last["trashed_at"], last["entry_id"]]))


def _suggest_name(tree: _Tree, parent_id: str | None, name: str, budget: int) -> tuple[str, str]:
    stem, dot, suffix = name.rpartition(".")
    if not stem:
        stem, dot, suffix = name, "", ""
    ext = dot + suffix
    for i in range(1, MAX_ENTRIES_PER_ROOM + 2):
        label = " (restored)" if i == 1 else f" (restored {i})"
        remaining = budget - len(label)
        if remaining < 0:
            break
        kept_ext = ext if len(ext.encode()) < remaining else ""
        kept_stem = stem.encode()[: remaining - len(kept_ext.encode())].decode(errors="ignore")
        candidate, key = normalize_name(f"{kept_stem}{label}{kept_ext}")
        if tree.child(parent_id, key) is None:
            return candidate, key
    raise InvalidPathError(message="There is no room for a restored name at this destination.")


def restore_trash(
    storage_root: Path,
    access: RoomAccess,
    *,
    entry_id: str,
    expected_etag: str,
    parent_id: str | None | EllipsisType = _UNSET,
    name: str | None = None,
    on_conflict: Literal["fail", "rename"] = "fail",
) -> EntryInfo:
    """Restore a trash root to its original location or an explicit live destination."""
    require_write_permission(access)
    with _tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id, trash=True)
        _check_etag(row, expected_etag)
        destination = row["original_parent_id"] if parent_id is _UNSET else parent_id
        try:
            parent = tree.folder_path(destination)
        except (EntryNotFoundError, InvalidPathError):
            msg = "restore_parent_missing"
            raise InvalidMoveError(msg, "Choose a live folder to restore this entry into.") from None
        name, key = normalize_name(row["name"] if name is None else name)
        budget = _name_budget(tree, parent, entry_id=entry_id)
        _check_budget(name, budget)
        if tree.child(destination, key) is not None:
            suggested, suggested_key = _suggest_name(tree, destination, name, budget)
            if on_conflict == "fail":
                raise NameConflictError(suggested)
            name, key = suggested, suggested_key
        tree.conn.execute(
            "UPDATE entries SET parent_id = ?, name = ?, name_key = ? WHERE room_id = ? AND entry_id = ?",
            (destination, name, key, tree.room_id, entry_id),
        )
        now = store.timestamp_ms()
        tree.conn.execute(
            """UPDATE entries SET trashed_at = NULL, trashed_by = NULL, trash_root_id = NULL, original_parent_id = NULL,
                                  original_path = NULL, generation = generation + 1, updated_at = ?, updated_by = ?
               WHERE room_id = ? AND trash_root_id = ?""",
            (now, access.actor_id, tree.room_id, entry_id),
        )
        tree.bump(access, now, destination)
        return tree.info(tree.entry(entry_id))


def purge_trash(storage_root: Path, access: RoomAccess, *, entry_id: str, expected_etag: str) -> None:
    """Permanently remove one trash subtree, subject to whole-subtree authorization."""
    with store.database(storage_root) as conn:
        tree = _Tree(storage_root, conn, access.room_id)
        with begun(conn, write=True):
            row = tree.entry(entry_id, trash=True)
            require_purge_permission(access, [] if access.is_moderator else tree.creators(entry_id))
            _check_etag(row, expected_etag)
            candidates = store.delete_trash_root(conn, tree.room_id, entry_id)
        store.collect_blobs(storage_root, conn, candidates)
