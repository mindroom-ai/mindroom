"""Shared room-tree queries, transactions, and mutation preconditions."""

from __future__ import annotations

import base64
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.room_files import store
from mindroom.room_files.models import (
    MAX_ENTRIES_PER_ROOM,
    MAX_FILE_BYTES,
    MAX_INLINE_BYTES,
    MAX_NAME_BYTES,
    MAX_PAGE_LIMIT,
    MAX_PATH_BYTES,
    MAX_ROOM_BYTES,
    MAX_TREE_DEPTH,
    EntryInfo,
    EntryNotFoundError,
    InvalidMoveError,
    InvalidPathError,
    RoomQuotaInfo,
    StaleEtagError,
    VersionInfo,
    split_virtual_path,
)
from mindroom.sqlite_utils import begun

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.room_files.models import RoomAccess

__all__ = [
    "SUBTREE",
    "VERSION_COLUMNS",
    "Tree",
    "check_etag",
    "check_name_budget",
    "entry_etag",
    "open_tree",
    "page_cursor",
    "page_key",
    "version_info",
]

SUBTREE = """
WITH RECURSIVE subtree(entry_id, suffix, depth) AS (
    SELECT :entry_id, '', 0
    UNION ALL
    SELECT e.entry_id, subtree.suffix || '/' || e.name, subtree.depth + 1 FROM subtree
    JOIN entries AS e ON e.room_id = :room_id AND e.parent_id = subtree.entry_id
)
"""

VERSION_COLUMNS = "version_number, sha256, size_bytes, mime_type, actor_id, created_at, restored_from_version"


def entry_etag(row: sqlite3.Row) -> str:
    """Render a generation-specific tag for a room entry."""
    return f"{row['entry_id']}.{row['generation']}"


def check_etag(row: sqlite3.Row, expected: str | None) -> None:
    """Require the current generation for a conditional write."""
    if expected != (current := entry_etag(row)):
        raise StaleEtagError(current, row["current_version"])


def version_info(row: sqlite3.Row) -> VersionInfo:
    """Convert a stored revision to response metadata."""
    return VersionInfo(
        version_number=row["version_number"],
        sha256=row["sha256"],
        size_bytes=row["size_bytes"],
        mime_type=row["mime_type"],
        actor_id=row["actor_id"],
        created_at=store.iso_time(row["created_at"]),
        restored_from_version=row["restored_from_version"],
    )


def page_key(cursor: str | None, limit: int, kind: str) -> str:
    """Validate page inputs and decode a cursor for this listing."""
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


def page_cursor(kind: str, key: str | int) -> str:
    """Encode a keyset cursor scoped to one kind of listing."""
    return base64.urlsafe_b64encode(f"{kind}:{key}".encode()).decode()


def _entry_cursor(row: sqlite3.Row) -> str:
    # NFC names and textual UUIDs fit in under 3 KiB after base64, even at both tree limits.
    segments = row["sort_key"].split("/")
    ids = "/".join(segment.partition("!")[2] for segment in segments)
    return page_cursor("entries", f"{segments[-1][0]}:{ids}:{row['path']}")


def _entry_sort_key(key: str) -> str:
    if not key:
        return ""
    kind, _, rest = key.partition(":")
    ids, _, path = rest.partition(":")
    entry_ids = ids.split("/")
    try:
        names = split_virtual_path(path)
    except InvalidPathError:
        raise InvalidPathError(message="Invalid page cursor.") from None
    if (
        kind not in {"0", "1"}
        or len(names) != len(entry_ids)
        or any(re.fullmatch(r"[0-9a-f]{32}", entry_id) is None for entry_id in entry_ids)
    ):
        raise InvalidPathError(message="Invalid page cursor.")
    # Every nonterminal component is a folder. Match SQLite's uppercase hex ordering.
    segments = [
        f"0{name.casefold().encode().hex().upper()}!{entry_id}" for name, entry_id in zip(names, entry_ids, strict=True)
    ]
    segments[-1] = kind + segments[-1][1:]
    return "/".join(segments)


@dataclass(frozen=True, slots=True)
class Tree:
    """One room's view of an open metadata transaction."""

    root: Path
    conn: sqlite3.Connection
    room_id: str

    def entry(self, entry_id: str, *, trash: bool = False) -> sqlite3.Row:
        """Find a live entry or, when requested, a detached trash root."""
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
        """Look up a live sibling by its case-folded name."""
        return self.conn.execute(
            """SELECT * FROM entries WHERE room_id = ? AND COALESCE(parent_id, '') = ?
               AND name_key = ? AND trashed_at IS NULL""",
            (self.room_id, parent_id or "", name_key),
        ).fetchone()

    def path(self, row: sqlite3.Row) -> str:
        """Walk ancestors to render the virtual path."""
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
        """Resolve a live folder or the implicit root to a virtual path."""
        if entry_id is None:
            return ""
        row = self.entry(entry_id)
        if row["kind"] != "folder":
            raise InvalidPathError(message="The parent entry must be a folder.")
        return self.path(row)

    def version(self, row: sqlite3.Row, number: int | None = None) -> VersionInfo:
        """Load the current or selected immutable revision."""
        current = row["current_version"]
        if current is None:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        number = current if number is None else number
        if not 1 <= number <= current:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        version = self.conn.execute(
            f"SELECT {VERSION_COLUMNS} FROM versions WHERE room_id = ? AND entry_id = ? AND version_number = ?",  # noqa: S608 - fixed SQL; all caller values are bound
            (self.room_id, row["entry_id"], number),
        ).fetchone()
        if version is None:
            msg = "version_not_found"
            raise EntryNotFoundError(msg)
        return version_info(version)

    def info(self, row: sqlite3.Row, *, path: str | None = None) -> EntryInfo:
        """Render live entry metadata, reusing the caller's path if available."""
        return EntryInfo(
            row["entry_id"],
            row["parent_id"],
            row["kind"],
            row["name"],
            self.path(row) if path is None else path,
            entry_etag(row),
            row["created_by"],
            store.iso_time(row["created_at"]),
            store.iso_time(row["updated_at"]),
            row["updated_by"],
            self.version(row) if row["current_version"] is not None else None,
        )

    def quota(self) -> RoomQuotaInfo:
        """Count retained revisions and entries, including trash."""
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
        """Advance each touched entry's generation once."""
        self.conn.executemany(
            "UPDATE entries SET generation = generation + 1, updated_at = ?, updated_by = ? WHERE room_id = ? AND entry_id = ?",
            ((now, access.actor_id, self.room_id, entry_id) for entry_id in set(entry_ids) if entry_id is not None),
        )

    def resolve(self, parts: tuple[str, ...]) -> sqlite3.Row:
        """Find a live entry by its normalized path components."""
        parent_id = None
        row = None
        for name in parts:
            row = self.child(parent_id, name.casefold())
            if row is None:
                break
            parent_id = row["entry_id"]
        if row is None:
            raise EntryNotFoundError
        return row

    def name_budget(self, parent: str, *, entry_id: str | None = None, parent_id: str | None = None) -> int:
        """Calculate the remaining UTF-8 name budget for a subtree destination."""
        depth, size, cycle = (
            (0, 0, 0)
            if entry_id is None
            else self.conn.execute(
                SUBTREE  # noqa: S608 - fixed SQL; all caller values are bound
                + "SELECT MAX(depth), MAX(length(CAST(suffix AS BLOB))), MAX(entry_id IS :parent_id) FROM subtree",
                {"room_id": self.room_id, "entry_id": entry_id, "parent_id": parent_id},
            ).fetchone()
        )
        if cycle:
            msg = "invalid_move"
            raise InvalidMoveError(msg, "A folder cannot be moved into its own subtree.")
        if (parent.count("/") + 1 if parent else 0) + 1 + depth > MAX_TREE_DEPTH:
            raise InvalidPathError(message="The destination exceeds the room-file tree depth limit.")
        return min(MAX_NAME_BYTES, MAX_PATH_BYTES - size - (len(parent.encode()) + 1 if parent else 0))

    def list_entries(
        self,
        parent_id: str | None,
        *,
        recursive: bool,
        after: str,
        limit: int,
    ) -> tuple[list[EntryInfo], str | None]:
        """List live children or walk the tree in depth-first, folder-first order."""
        parent_path = self.folder_path(parent_id)
        prefix = parent_path + "/" if parent_path else ""
        # Hex preserves UTF-8 ordering; '!' makes a shorter sibling key sort before its extensions.
        rows = self.conn.execute(
            """WITH RECURSIVE walk(entry_id, path, sort_key) AS (
                   SELECT entry_id, name, (kind = 'file') || hex(name_key) || '!' || entry_id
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
                "room_id": self.room_id,
                "parent_id": parent_id,
                "recursive": recursive,
                "after": _entry_sort_key(after),
                "limit": limit + 1,
            },
        ).fetchall()
        return [self.info(row, path=prefix + row["path"]) for row in rows[:limit]], (
            _entry_cursor(rows[limit - 1]) if len(rows) > limit else None
        )


def check_name_budget(name: str, budget: int) -> None:
    """Reject a name that exceeds the destination byte budget."""
    if len(name.encode()) > budget:
        raise InvalidPathError(message="The destination exceeds the room-file path length limit.")


@contextmanager
def open_tree(storage_root: Path, room_id: str, *, write: bool = False) -> Iterator[Tree]:
    """Open one room's tree in a read or write transaction."""
    with store.database(storage_root) as conn, begun(conn, write=write):
        yield Tree(storage_root, conn, room_id)
