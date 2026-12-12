"""SQLite index and durable blob storage behavior."""

from __future__ import annotations

import os
import sqlite3
import stat
from contextlib import closing, contextmanager
from threading import Event
from typing import TYPE_CHECKING

import pytest

from mindroom.path_confinement import open_directory_within_root
from mindroom.room_files import operations as files
from mindroom.room_files import store, trash
from mindroom.room_files.models import RoomAccessUnavailableError
from tests.room_files.support import ALICE, ALICE_WRITER, BOB, OTHER_ROOM, ROOM, blob_path, trash_latest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_DB = "tracking/room_files/index.sqlite3"


@pytest.mark.parametrize("create", [True, False])
def test_existing_database_does_not_open_an_extra_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    create: bool,
) -> None:
    """An extra open and close of the index would drop the process's POSIX SQLite locks."""
    with store.database(tmp_path):
        pass
    index = tmp_path / _DB
    original_open = os.open
    raw_index_opens: list[str] = []

    def track_open(path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        name = os.fspath(path)
        if name in {index.name, str(index)}:
            raw_index_opens.append(name)
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", track_open)
    with store.database(tmp_path, create=create) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert raw_index_opens == []


@pytest.mark.parametrize("create", [True, False])
def test_database_rejects_symlink_to_a_valid_index(tmp_path: Path, *, create: bool) -> None:
    """No opener may follow a symlink, even when it points to a usable SQLite database."""
    with store.database(tmp_path):
        pass
    index = tmp_path / _DB
    outside = index.rename(tmp_path / "outside.sqlite3")
    index.symlink_to(outside)

    with pytest.raises(RoomAccessUnavailableError) as exc, store.database(tmp_path, create=create):
        pytest.fail("SQLite followed a symlink to the relocated index")
    assert exc.value.code == "storage_unavailable"


def test_database_accepts_index_created_during_exclusive_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If another process creates a regular index first, validate it without reopening it directly."""
    with store.database(tmp_path / "other"):
        pass
    other_index = tmp_path / "other" / _DB
    index = tmp_path / _DB
    original_open = os.open

    def concurrent_create(path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if path == index.name:
            assert flags & os.O_EXCL
            assert flags & os.O_NOFOLLOW
            assert mode == 0o600
            other_index.rename(index)
        return original_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", concurrent_create)
    with store.database(tmp_path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert not other_index.exists()


def test_sqlite_schema_uses_composite_keys_and_checked_rows(tmp_path: Path) -> None:
    """The database enforces isolation and sibling uniqueness independently of Python."""
    root = files.create_folder(tmp_path, ALICE_WRITER, name="root")
    assert stat.S_IMODE((tmp_path / _DB).stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / _DB).parent.stat().st_mode) == 0o700
    with store.database(tmp_path) as conn:
        for pragma, value in [
            ("journal_mode", "delete"),
            ("foreign_keys", 1),
            ("synchronous", 3),
            ("busy_timeout", 10_000),
            ("user_version", 1),
        ]:
            assert conn.execute(f"PRAGMA {pragma}").fetchone()[0] == value
        insert = """INSERT INTO entries (room_id, entry_id, parent_id, kind, name, name_key, created_by, created_at,
                                         updated_at, updated_by) VALUES (?, ?, ?, 'folder', ?, ?, ?, 0, 0, ?)"""
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            conn.execute(insert, (OTHER_ROOM, "child", root.entry_id, "child", "child", ALICE, ALICE))
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            conn.execute(insert, (ROOM, "duplicate", None, "Root", "root", ALICE, ALICE))
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            conn.execute(insert, (ROOM, "loop", "loop", "loop", "loop", ALICE, ALICE))
        conn.execute(insert, (OTHER_ROOM, root.entry_id, None, "Another", "another", BOB, BOB))
    assert files.get_entry(tmp_path, ROOM, root.entry_id).name == "root"
    assert files.get_entry(tmp_path, OTHER_ROOM, root.entry_id).name == "Another"


def test_future_schema_is_not_touched(tmp_path: Path) -> None:
    """A new producer's schema cannot be initialized over or read by an old one."""
    files.get_room_quota(tmp_path, ROOM)
    with closing(sqlite3.connect(tmp_path / _DB)) as conn:
        conn.execute("PRAGMA user_version = 99")
    with pytest.raises(RoomAccessUnavailableError) as exc:
        files.create_folder(tmp_path, ALICE_WRITER, name="no-op")
    assert exc.value.code == "storage_unavailable"
    with closing(sqlite3.connect(tmp_path / _DB)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 99
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


def test_blob_storage_does_not_follow_symlinks(tmp_path: Path) -> None:
    """A content digest cannot redirect reads or publication outside runtime-owned storage."""
    payload = b"xyz"
    entry = files.create_file(tmp_path, ALICE_WRITER, name="test", content_bytes=payload)
    blob = blob_path(tmp_path, payload)
    assert stat.S_IMODE(blob.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(blob.stat().st_mode) == 0o600
    outside = tmp_path / "unrelated"
    outside.write_bytes(b"bad")
    blob.unlink()
    blob.symlink_to(outside)
    with pytest.raises(RoomAccessUnavailableError):
        files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    with pytest.raises(RoomAccessUnavailableError):
        files.create_file(tmp_path, ALICE_WRITER, name="other", content_bytes=payload)
    assert outside.read_bytes() == b"bad"


def test_blob_storage_reports_non_regular_blob_as_unavailable(tmp_path: Path) -> None:
    """Reading or publishing against a non-file digest reports a storage error without replacing it."""
    payload = b"xyz"
    entry = files.create_file(tmp_path, ALICE_WRITER, name="file", content_bytes=payload)
    blob = blob_path(tmp_path, payload)
    blob.unlink()
    blob.mkdir()
    with pytest.raises(RoomAccessUnavailableError) as read_error:
        files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    with pytest.raises(RoomAccessUnavailableError) as write_error:
        files.create_file(tmp_path, ALICE_WRITER, name="other", content_bytes=payload)
    assert read_error.value.code == write_error.value.code == "storage_unavailable"
    assert blob.is_dir()
    assert files.list_entries(tmp_path, ROOM) == ([entry], None)


def test_upload_repairs_truncated_blob(tmp_path: Path) -> None:
    """Re-uploading the same bytes repairs a truncated blob instead of reusing it."""
    payload = b"complete contents"
    entry = files.create_file(tmp_path, ALICE_WRITER, name="note", content_bytes=payload)
    blob_path(tmp_path, payload).write_bytes(b"complete")

    files.update_file(tmp_path, ALICE_WRITER, entry_id=entry.entry_id, expected_etag=entry.etag, content_bytes=payload)

    _, version, data = files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    assert (version.version_number, data) == (2, payload)


def test_failed_metadata_commit_leaves_only_collectible_blob_and_rolls_back_parents(tmp_path: Path) -> None:
    """A failed SQLite write can orphan durable bytes but never expose partial metadata or create parents."""
    files.get_room_quota(tmp_path, ROOM)
    with store.database(tmp_path) as conn:
        conn.execute("""CREATE TRIGGER fail_version BEFORE INSERT ON versions
                        BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(RoomAccessUnavailableError):
        files.write_file_at_path(
            tmp_path,
            ALICE_WRITER,
            path="one/two/file",
            content_bytes=b"uncommitted",
            expected_etag=None,
            mime_type=None,
            create_parents=True,
        )
    orphan = blob_path(tmp_path, b"uncommitted")
    assert orphan.read_bytes() == b"uncommitted"
    assert files.get_room_quota(tmp_path, ROOM).entry_count == 0
    assert store.purge_expired_trash(tmp_path) == 0
    assert orphan.exists()
    assert store.purge_expired_trash(tmp_path, now_ms=store.timestamp_ms() + 3600_001) == 0
    assert not orphan.exists()


@pytest.mark.parametrize("mode", ["manual", "scheduled", "orphan"])
def test_blob_gc_requires_durable_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """If journal removal cannot be synced, leave the blob for a later sweep."""
    payload = b"retained on sync failure"
    blob = blob_path(tmp_path, payload)
    if mode == "orphan":
        files.get_room_quota(tmp_path, ROOM)
        blob.parent.mkdir(parents=True)
        blob.write_bytes(payload)
        trashed = None
    else:
        entry = files.create_file(tmp_path, ALICE_WRITER, name="file", content_bytes=payload)
        trashed = trash_latest(tmp_path, entry)
    now = store.timestamp_ms() + store.TRASH_RETENTION_MS + 1_000
    index_directory = (tmp_path / _DB).parent.stat()
    fsync = os.fsync

    def fail_index_sync(fd: int) -> None:
        if os.path.samestat(os.fstat(fd), index_directory):
            msg = "index directory sync failed"
            raise OSError(msg)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", fail_index_sync)
    if mode == "manual":
        assert trashed is not None
        trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=trashed.entry_id, expected_etag=trashed.etag)
    else:
        with pytest.raises(RoomAccessUnavailableError, match="storage is unavailable"):
            store.purge_expired_trash(tmp_path, now_ms=now)
    assert files.get_room_quota(tmp_path, ROOM).entry_count == 0
    assert blob.read_bytes() == payload


def test_blob_publication_failure_rolls_back_existing_etag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A write or fsync failure may not replace the current revision or consume its ETag."""
    entry = files.create_file(tmp_path, ALICE_WRITER, name="stable", content_bytes=b"old")

    def fail(*_args: object) -> None:
        msg = "injected I/O error"
        raise OSError(msg)

    monkeypatch.setattr(store, "publish_blob", fail)
    with pytest.raises(RoomAccessUnavailableError):
        files.update_file(
            tmp_path,
            ALICE_WRITER,
            entry_id=entry.entry_id,
            expected_etag=entry.etag,
            content_bytes=b"new",
        )
    latest, _, payload = files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    assert latest == entry
    assert payload == b"old"


def test_orphan_sweep_bounds_inspections_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Noise counts toward the scan budget but does not starve a valid orphan later in the scan."""
    files.get_room_quota(tmp_path, ROOM)
    orphan = blob_path(tmp_path, b"orphan")
    orphan.parent.mkdir(parents=True)
    orphan.touch()
    noise = orphan.parent / ".noise"
    noise.touch()
    later = orphan.with_name(orphan.name[:2] + "f" * 62)
    later.touch()
    now = store.timestamp_ms() + 3600_001
    opened: list[int] = []

    @contextmanager
    def track(root: Path, relative: str | Path) -> Iterator[int]:
        with open_directory_within_root(root, relative) as directory:
            if relative == orphan.parent.relative_to(root):
                opened.append(directory)
            yield directory

    monkeypatch.setattr(store, "open_directory_within_root", track)
    monkeypatch.setattr(store, "_ORPHAN_SCAN_LIMIT", 1)
    sweep = store.OrphanSweep()
    for passes in range(1, 4):
        assert store.purge_expired_trash(tmp_path, now_ms=now, sweep=sweep) == 0
        assert len(opened) == passes
        with pytest.raises(OSError, match="Bad file descriptor"):
            os.fstat(opened[-1])
        assert orphan.exists() == (passes < 2)
        assert later.exists() == (passes < 3)
    assert noise.exists()


def test_orphan_sweep_preserves_cursor_when_stopped_in_final_shard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An interrupted scan of shard ff must not look like a completed sweep."""
    shard = (tmp_path / _DB).parent / "blobs" / "ff"
    shard.mkdir(parents=True)
    (shard / ".cursor").touch()
    monkeypatch.setattr(store, "_ORPHAN_SCAN_LIMIT", 1)
    sweep, stop = store.OrphanSweep(), Event()
    scandir = os.scandir

    def interrupt(entries: Iterator[os.DirEntry[str]]) -> Iterator[os.DirEntry[str]]:
        for entry in entries:
            stop.set()
            yield entry

    @contextmanager
    def stopped_scan(directory: int) -> Iterator[Iterator[os.DirEntry[str]]]:
        with scandir(directory) as entries:
            yield interrupt(entries)

    with store.database(tmp_path) as conn:
        sweep.run(tmp_path, conn, cutoff_ms=0, limit=1, stop=stop)
        assert sweep._after == (255, ".cursor")
        with monkeypatch.context() as patch:
            patch.setattr(os, "scandir", stopped_scan)
            sweep.run(tmp_path, conn, cutoff_ms=0, limit=1, stop=stop)
        assert stop.is_set()
        assert sweep._after == (255, ".cursor")
