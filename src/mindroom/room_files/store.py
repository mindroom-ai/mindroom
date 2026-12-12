"""SQLite transactions, durable blob publication and garbage collection."""

from __future__ import annotations

import os
import re
import sqlite3
import stat
from contextlib import ExitStack, closing, contextmanager, suppress
from datetime import UTC, datetime
from heapq import nsmallest
from itertools import takewhile
from pathlib import Path
from threading import Event, Lock
from time import time_ns
from typing import TYPE_CHECKING

from mindroom.atomic_file import atomic_write_file_at
from mindroom.path_confinement import (
    open_directory_within_root,
    open_durable_directory_within_root,
    open_regular_file_at,
)
from mindroom.room_files.models import TRASH_RETENTION_DAYS, RoomAccessUnavailableError
from mindroom.sqlite_utils import begun, ensure_delete_journal

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

__all__ = [
    "TRASH_RETENTION_MS",
    "OrphanSweep",
    "collect_blobs",
    "database",
    "delete_trash_root",
    "iso_time",
    "open_blob",
    "publish_blob",
    "purge_expired_trash",
    "storage_unavailable",
    "timestamp_ms",
]

_SUBDIR = Path("tracking/room_files")
_DB_NAME = "index.sqlite3"
_INDEX_CREATION_LOCK = Lock()
_HOUR_MS = 3600_000
TRASH_RETENTION_MS = TRASH_RETENTION_DAYS * 24 * _HOUR_MS
_BLOB_NAME = re.compile(r"[0-9a-f]{64}")
_TEMP_NAME = re.compile(r"\.mindroom-[0-9a-f]{32}\.tmp")
_ORPHAN_SCAN_LIMIT = 4096

_SCHEMA = """
CREATE TABLE entries (
    room_id TEXT NOT NULL, entry_id TEXT NOT NULL, parent_id TEXT,
    kind TEXT NOT NULL CHECK (kind IN ('file', 'folder')),
    name TEXT NOT NULL CHECK (length(name) > 0), name_key TEXT NOT NULL CHECK (length(name_key) > 0),
    current_version INTEGER, created_by TEXT NOT NULL, created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL, updated_by TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 1 CHECK (generation >= 1),
    trashed_at INTEGER, trashed_by TEXT, trash_root_id TEXT, original_parent_id TEXT, original_path TEXT,
    PRIMARY KEY (room_id, entry_id),
    FOREIGN KEY (room_id, parent_id) REFERENCES entries (room_id, entry_id) ON DELETE CASCADE,
    CHECK (parent_id IS NULL OR parent_id <> entry_id),
    CHECK ((kind = 'folder') = (current_version IS NULL)),
    CHECK ((trashed_at IS NULL) = (trashed_by IS NULL) AND (trashed_at IS NULL) = (trash_root_id IS NULL)),
    CHECK (trashed_at IS NOT NULL OR (original_parent_id IS NULL AND original_path IS NULL))
);
CREATE UNIQUE INDEX entries_live_sibling ON entries(room_id, COALESCE(parent_id, ''), name_key) WHERE trashed_at IS NULL;
CREATE INDEX entries_children ON entries(room_id, parent_id, trashed_at, kind, name_key, entry_id);
CREATE INDEX entries_trash_roots ON entries(trashed_at, room_id, entry_id) WHERE trashed_at IS NOT NULL AND parent_id IS NULL;
CREATE INDEX entries_trash_subtree ON entries(room_id, trash_root_id) WHERE trash_root_id IS NOT NULL;
CREATE TABLE versions (
    room_id TEXT NOT NULL, entry_id TEXT NOT NULL, version_number INTEGER NOT NULL CHECK (version_number >= 1),
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64 AND sha256 NOT GLOB '*[^0-9a-f]*'),
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0), mime_type TEXT NOT NULL, actor_id TEXT NOT NULL,
    created_at INTEGER NOT NULL, restored_from_version INTEGER,
    PRIMARY KEY (room_id, entry_id, version_number),
    FOREIGN KEY (room_id, entry_id) REFERENCES entries (room_id, entry_id) ON DELETE CASCADE
);
CREATE INDEX versions_blob_refs ON versions(sha256);
CREATE INDEX versions_room_sizes ON versions(room_id, size_bytes);
PRAGMA user_version = 1;
"""


def timestamp_ms() -> int:
    """Current UTC epoch time in milliseconds."""
    return time_ns() // 1_000_000


def iso_time(ms: int) -> str:
    """Render a stored UTC timestamp for a response."""
    return datetime.fromtimestamp(ms / 1000, UTC).isoformat().replace("+00:00", "Z")


def storage_unavailable() -> RoomAccessUnavailableError:
    """Report inaccessible or unsupported storage without exposing host paths."""
    return RoomAccessUnavailableError("storage_unavailable", "Room-file storage is unavailable.")


def _ensure_index_file(directory: int, *, create: bool) -> None:
    # Don't let another thread open SQLite on a new inode before we close the creation FD.
    with _INDEX_CREATION_LOCK:
        try:
            info = os.stat(_DB_NAME, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            if not create:
                raise
            try:
                fd = open_regular_file_at(directory, _DB_NAME, os.O_RDWR | os.O_CREAT | os.O_EXCL, mode=0o600)
            except FileExistsError:
                info = os.stat(_DB_NAME, dir_fd=directory, follow_symlinks=False)
            else:
                os.close(fd)
                return
        # Closing any FD for an existing index would release this process's POSIX SQLite locks.
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise storage_unavailable()


@contextmanager
def database(storage_root: Path, *, create: bool = True) -> Iterator[sqlite3.Connection]:
    """Open a short-lived connection in the primary's private storage directory."""
    index = storage_root / _SUBDIR / _DB_NAME
    try:
        missing = create and not index.exists(follow_symlinks=False)
        if missing:
            storage_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory_context = (
            open_durable_directory_within_root(storage_root, _SUBDIR, mode=0o700)
            if missing
            else open_directory_within_root(storage_root, _SUBDIR)
        )
        with directory_context as directory:
            _ensure_index_file(directory, create=create)
            # SQLite opens the companion rollback journal by name; this directory is runtime-owned.
            with closing(sqlite3.connect(index, isolation_level=None)) as conn:
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout = 10000")
                conn.execute("PRAGMA foreign_keys = ON")
                # In DELETE journal mode, EXTRA also syncs the directory after journal removal.
                conn.execute("PRAGMA synchronous = EXTRA")
                _prepare_database(conn, directory)
                yield conn
    except (sqlite3.Error, OSError) as error:
        raise storage_unavailable() from error


def _prepare_database(conn: sqlite3.Connection, directory: int) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in {0, 1}:
        raise storage_unavailable()
    ensure_delete_journal(conn)
    if version == 0:
        with begun(conn, write=True):
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                # Make even a concurrent opener's newly created index durable before committing its schema.
                os.fsync(directory)
                # executescript would implicitly commit; schema setup is one write transaction.
                for statement in _SCHEMA.strip().rstrip(";").split(";"):
                    conn.execute(statement)
            elif version != 1:
                raise storage_unavailable()


@contextmanager
def _blob_storage_errors() -> Iterator[None]:
    try:
        yield
    except (OSError, ValueError) as error:
        raise storage_unavailable() from error


def publish_blob(storage_root: Path, sha256: str, payload: bytes) -> None:
    """Publish a complete blob before committing a reference, under the database write lock."""
    with (
        _blob_storage_errors(),
        open_durable_directory_within_root(storage_root, _SUBDIR / "blobs" / sha256[:2], mode=0o700) as directory,
    ):
        try:
            fd = open_regular_file_at(directory, sha256)
        except FileNotFoundError:
            complete = False
        else:
            try:
                complete = os.fstat(fd).st_size == len(payload)
            finally:
                os.close(fd)
        if not complete:
            with atomic_write_file_at(directory, sha256, file_mode=0o600) as output:
                output.write(payload)
        os.fsync(directory)


def open_blob(storage_root: Path, sha256: str, size_bytes: int) -> int:
    """Pin the immutable bytes before the reader releases its SQLite transaction."""
    with _blob_storage_errors(), ExitStack() as cleanup:
        with open_directory_within_root(storage_root, _SUBDIR / "blobs" / sha256[:2]) as directory:
            fd = open_regular_file_at(directory, sha256)
            cleanup.callback(os.close, fd)
        if os.fstat(fd).st_size != size_bytes:
            raise storage_unavailable()
        cleanup.pop_all()
        return fd


def delete_trash_root(conn: sqlite3.Connection, room_id: str, entry_id: str) -> set[str]:
    """Delete an already-checked trash root and collect possible blob GC candidates."""
    candidates = {
        row[0]
        for row in conn.execute(
            """SELECT DISTINCT v.sha256 FROM entries AS e JOIN versions AS v USING (room_id, entry_id)
               WHERE e.room_id = ? AND e.trash_root_id = ?""",
            (room_id, entry_id),
        )
    }
    conn.execute("DELETE FROM entries WHERE room_id = ? AND entry_id = ?", (room_id, entry_id))
    return candidates


def _referenced(conn: sqlite3.Connection, sha256: str) -> bool:
    return conn.execute("SELECT 1 FROM versions WHERE sha256 = ? LIMIT 1", (sha256,)).fetchone() is not None


def _unlink_after_index_sync(storage_root: Path, directory: int, name: str) -> None:
    # Require a successful index directory sync under the GC write lock before unlinking a blob.
    with open_directory_within_root(storage_root, _SUBDIR) as index_directory:
        os.fsync(index_directory)
    os.unlink(name, dir_fd=directory)


def collect_blobs(
    storage_root: Path,
    conn: sqlite3.Connection,
    candidates: Iterable[str],
    *,
    stop: Event | None = None,
) -> None:
    """After metadata commit, recheck cross-room references while excluding publishers."""
    for sha256 in candidates:
        if stop is not None and stop.is_set():
            # Unvisited candidates are now orphans and are safe for a later sweep.
            return
        with begun(conn, write=True):
            if not _referenced(conn, sha256):
                with (
                    suppress(FileNotFoundError),
                    open_directory_within_root(storage_root, _SUBDIR / "blobs" / sha256[:2]) as directory,
                ):
                    _unlink_after_index_sync(storage_root, directory, sha256)


def _collect_orphan(storage_root: Path, conn: sqlite3.Connection, directory: int, name: str, cutoff_ms: int) -> bool:
    with begun(conn, write=True), suppress(FileNotFoundError):
        info = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if stat.S_ISREG(info.st_mode) and info.st_mtime_ns // 1_000_000 < cutoff_ms and not _referenced(conn, name):
            _unlink_after_index_sync(storage_root, directory, name)
            return True
    return False


class OrphanSweep:
    """Resume a bounded sweep across hourly passes, retaining only the last inspected key."""

    def __init__(self) -> None:
        self._root: Path | None = None
        self._after = (0, "")

    def run(self, storage_root: Path, conn: sqlite3.Connection, cutoff_ms: int, limit: int, stop: Event) -> None:
        """Bound candidate inspections and deletions, closing all directories before returning."""
        if storage_root != self._root:
            self._root = storage_root
            self._after = (0, "")
        remaining = _ORPHAN_SCAN_LIMIT
        first_shard, last_name = self._after
        for shard in range(first_shard, 256):
            if stop.is_set():
                return
            prefix = f"{shard:02x}"
            with (
                suppress(FileNotFoundError),
                open_directory_within_root(storage_root, _SUBDIR / "blobs" / prefix) as directory,
            ):
                # Read names only to select a bounded window in lexical order, even if the cursor entry was deleted.
                with os.scandir(directory) as entries:
                    names = nsmallest(
                        remaining,
                        (e.name for e in takewhile(lambda _: not stop.is_set(), entries) if e.name > last_name),
                    )
                for name in names:
                    if stop.is_set():
                        return
                    self._after = (shard, name)
                    remaining -= 1
                    valid = _TEMP_NAME.fullmatch(name) or (name.startswith(prefix) and _BLOB_NAME.fullmatch(name))
                    if valid and _collect_orphan(storage_root, conn, directory, name, cutoff_ms):
                        limit -= 1
                    if remaining == 0 or limit == 0:
                        return
            last_name = ""
        if not stop.is_set():
            self._after = (0, "")


def _has_index(storage_root: Path) -> bool:
    # Distinguish missing storage from probe errors on every supported Python version.
    try:
        return stat.S_ISREG((storage_root / _SUBDIR / _DB_NAME).stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError as error:
        raise storage_unavailable() from error


def purge_expired_trash(
    storage_root: Path,
    *,
    now_ms: int | None = None,
    batch_limit: int = 200,
    stop: Event | None = None,
    sweep: OrphanSweep | None = None,
) -> int:
    """Purge expired trash roots and sweep abandoned blobs, stopping between units of work."""
    if batch_limit < 1:
        msg = "Trash maintenance needs a positive batch size."
        raise ValueError(msg)
    if not _has_index(storage_root):
        return 0
    stop = Event() if stop is None else stop
    if stop.is_set():
        return 0
    now_ms = timestamp_ms() if now_ms is None else now_ms
    count = 0
    with database(storage_root, create=False) as conn:
        while not stop.is_set():
            candidates: set[str] = set()
            with begun(conn, write=True):
                roots = conn.execute(
                    """SELECT room_id, entry_id FROM entries WHERE trashed_at < ? AND parent_id IS NULL
                       ORDER BY trashed_at, room_id, entry_id LIMIT ?""",
                    (now_ms - TRASH_RETENTION_MS, batch_limit),
                ).fetchall()
                for root in roots:
                    if stop.is_set():
                        break
                    candidates.update(delete_trash_root(conn, *root))
                    count += 1
            collect_blobs(storage_root, conn, candidates, stop=stop)
            if len(roots) < batch_limit:
                break
        if not stop.is_set():
            orphan_sweep = OrphanSweep() if sweep is None else sweep
            orphan_sweep.run(storage_root, conn, now_ms - _HOUR_MS, batch_limit, stop)
    return count
