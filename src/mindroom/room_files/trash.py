"""Detach, restore, and permanently remove room-file subtrees."""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import TYPE_CHECKING, Literal

from mindroom.room_files import store
from mindroom.room_files.access import require_purge_permission, require_write_permission
from mindroom.room_files.models import (
    DEFAULT_PAGE_LIMIT,
    MAX_ENTRIES_PER_ROOM,
    EntryNotFoundError,
    InvalidMoveError,
    InvalidPathError,
    NameConflictError,
    RoomAccessForbiddenError,
    RoomFilesError,
    TrashedEntryInfo,
    normalize_name,
)
from mindroom.room_files.tree import SUBTREE, Tree, check_etag, entry_etag, open_tree, page_cursor, page_key
from mindroom.sqlite_utils import begun

if TYPE_CHECKING:
    from pathlib import Path
    from types import EllipsisType

    from mindroom.room_files.models import EntryInfo, RoomAccess

__all__ = ["list_trash", "purge_trash", "restore_trash", "trash_entry"]

logger = logging.getLogger(__name__)


def _require_purge(tree: Tree, access: RoomAccess, entry_id: str) -> None:
    if access.is_moderator:
        return
    rows = tree.conn.execute(
        """SELECT created_by FROM entries WHERE room_id = ? AND trash_root_id = ?
           UNION
           SELECT v.actor_id FROM versions AS v
           JOIN entries AS e ON e.room_id = v.room_id AND e.entry_id = v.entry_id
           WHERE e.room_id = ? AND e.trash_root_id = ?""",
        (tree.room_id, entry_id, tree.room_id, entry_id),
    )
    require_purge_permission(access, [row[0] for row in rows])


def _trash_info(tree: Tree, access: RoomAccess, row: sqlite3.Row) -> TrashedEntryInfo:
    entry_id = row["entry_id"]
    count, size = tree.conn.execute(
        """SELECT COUNT(*), COALESCE(SUM((SELECT SUM(size_bytes) FROM versions AS v
                                        WHERE v.room_id = e.room_id AND v.entry_id = e.entry_id)), 0)
           FROM entries AS e WHERE room_id = ? AND trash_root_id = ?""",
        (tree.room_id, entry_id),
    ).fetchone()
    try:
        _require_purge(tree, access, entry_id)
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
        etag=entry_etag(row),
        created_by=row["created_by"],
        created_at=store.iso_time(row["created_at"]),
        updated_at=store.iso_time(row["updated_at"]),
        trashed_at=store.iso_time(row["trashed_at"]),
        trashed_by=row["trashed_by"],
        expires_at=store.iso_time(row["trashed_at"] + store.TRASH_RETENTION_MS),
        current_version=tree.version(row) if row["current_version"] is not None else None,
        item_count=count,
        total_bytes=size,
        can_purge=can_purge,
    )


def trash_entry(storage_root: Path, access: RoomAccess, *, entry_id: str, expected_etag: str) -> TrashedEntryInfo:
    """Detach the live subtree as one restorable trash root."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id)
        check_etag(row, expected_etag)
        path, now = tree.path(row), store.timestamp_ms()
        tree.conn.execute(
            SUBTREE  # noqa: S608 - fixed SQL; all caller values are bound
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
        return _trash_info(tree, access, tree.entry(entry_id, trash=True))


def list_trash(
    storage_root: Path,
    access: RoomAccess,
    *,
    cursor: str | None = None,
    limit: int = DEFAULT_PAGE_LIMIT,
) -> tuple[list[TrashedEntryInfo], str | None]:
    """List detached trash roots, newest first, with per-subtree purge permissions."""
    after = page_key(cursor, limit, "trash")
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
    with open_tree(storage_root, access.room_id) as tree:
        rows = tree.conn.execute(
            """SELECT * FROM entries WHERE room_id = ? AND parent_id IS NULL AND trashed_at IS NOT NULL
               AND (? IS NULL OR (trashed_at, entry_id) < (?, ?)) ORDER BY trashed_at DESC, entry_id DESC LIMIT ?""",
            (tree.room_id, timestamp, timestamp, entry_id, limit + 1),
        ).fetchall()
        results = [_trash_info(tree, access, row) for row in rows[:limit]]
        if len(rows) <= limit:
            return results, None
        last = rows[limit - 1]
        return results, page_cursor("trash", json.dumps([last["trashed_at"], last["entry_id"]]))


def _suggest_name(tree: Tree, parent_id: str | None, name: str, budget: int) -> tuple[str, str]:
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
    parent_id: str | None | EllipsisType = ...,
    name: str | None = None,
    on_conflict: Literal["fail", "rename"] = "fail",
) -> EntryInfo:
    """Restore a trash root to its original location or an explicit live destination."""
    require_write_permission(access)
    with open_tree(storage_root, access.room_id, write=True) as tree:
        row = tree.entry(entry_id, trash=True)
        check_etag(row, expected_etag)
        destination = row["original_parent_id"] if parent_id is ... else parent_id
        try:
            parent_prefix = tree.folder_prefix(destination)
        except (EntryNotFoundError, InvalidPathError):
            msg = "restore_parent_missing"
            raise InvalidMoveError(msg, "Choose a live folder to restore this entry into.") from None
        name, key = normalize_name(row["name"] if name is None else name)
        budget = tree.check_name_budget(name, parent_prefix, entry_id=entry_id)
        if tree.child(destination, key) is not None:
            try:
                suggested, suggested_key = _suggest_name(tree, destination, name, budget)
            except InvalidPathError:
                if on_conflict == "fail":
                    raise NameConflictError from None
                raise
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
        tree = Tree(storage_root, conn, access.room_id)
        with begun(conn, write=True):
            row = tree.entry(entry_id, trash=True)
            _require_purge(tree, access, entry_id)
            check_etag(row, expected_etag)
            candidates = store.delete_trash_root(conn, tree.room_id, entry_id)
        try:
            store.collect_blobs(storage_root, conn, candidates)
        except (OSError, sqlite3.Error, RoomFilesError):
            # The purge is committed; the orphan sweep can reclaim any remaining blobs.
            logger.warning("Failed to collect blobs after purging room-file trash entry %s", entry_id, exc_info=True)
