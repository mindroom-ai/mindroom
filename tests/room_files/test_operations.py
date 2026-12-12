"""Tree, ETag, revision, retention, and isolation behavior against real SQLite."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from mindroom.room_files import operations as files
from mindroom.room_files import store
from mindroom.room_files.models import (
    MAX_ENTRIES_PER_ROOM,
    MAX_FILE_BYTES,
    MAX_INLINE_BYTES,
    MAX_MIME_TYPE_BYTES,
    MAX_ROOM_BYTES,
    EntryNotFoundError,
    FileTooLargeError,
    InvalidMimeTypeError,
    InvalidMoveError,
    InvalidPathError,
    NameConflictError,
    QuotaExceededError,
    RoomAccess,
    RoomAccessForbiddenError,
    RoomAccessUnavailableError,
    StaleEtagError,
    normalize_name,
    split_virtual_path,
)
from tests.room_files.support import ALICE, BOB, OTHER_ROOM, ROOM

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from mindroom.room_files.models import EntryInfo, TrashedEntryInfo

_ALICE = RoomAccess(ROOM, ALICE, True, False)
_BOB = RoomAccess(ROOM, BOB, True, False)
_MOD = RoomAccess(ROOM, "@mod:example.org", False, True)
_OTHER = RoomAccess(OTHER_ROOM, ALICE, True, False)
_DB = "tracking/room_files/index.sqlite3"


def _blob(root: Path, data: bytes) -> Path:
    digest = hashlib.sha256(data).hexdigest()
    return root / "tracking/room_files/blobs" / digest[:2] / digest


def _trash(root: Path, entry: EntryInfo, access: RoomAccess = _ALICE) -> TrashedEntryInfo:
    latest = files.get_entry(root, access.room_id, entry.entry_id)
    return files.trash_entry(root, access, entry_id=entry.entry_id, expected_etag=latest.etag)


@pytest.mark.parametrize("name", ["", ".", "..", "has/slash", "has\\slash", "\0", "\x81", "\ud800", "é" * 128])
def test_invalid_names(name: str) -> None:
    """Names cannot escape the virtual tree or exceed the byte limit."""
    with pytest.raises(InvalidPathError) as exc:
        normalize_name(name)
    assert exc.value.code == "invalid_name"


@pytest.mark.parametrize(
    "path",
    ["/a", "\\a", "a//b", "a/", "./a", "a/../b", "/".join(["d"] * 33), "/".join(["é" * 110] * 5)],
)
def test_invalid_paths(path: str) -> None:
    """Path separators, depth and byte length are checked before storage lookup."""
    with pytest.raises(InvalidPathError) as exc:
        split_virtual_path(path)
    assert exc.value.code == "invalid_path"


def test_folded_sibling_key_preserves_nfc_display_and_room_boundary(tmp_path: Path) -> None:
    """Different normalizations or casing cannot alias two live siblings or escape a room."""
    folder = files.create_folder(tmp_path, _ALICE, name="Cafe\u0301")
    first = files.create_file(tmp_path, _ALICE, name="Straße", content_bytes=b"abc", parent_id=folder.entry_id)
    assert first.path == "Café/Straße"
    assert files.resolve_path(tmp_path, ROOM, "CAFE\u0301/STRASSE") == first
    with pytest.raises(NameConflictError):
        files.create_folder(tmp_path, _ALICE, name="STRASSE", parent_id=folder.entry_id)
    with pytest.raises(EntryNotFoundError):
        files.create_file(tmp_path, _OTHER, name="copy", content_bytes=b"abc", parent_id=folder.entry_id)
    with pytest.raises(EntryNotFoundError):
        files.open_file_blob(tmp_path, OTHER_ROOM, first.entry_id)
    other = files.create_folder(tmp_path, _OTHER, name="CAFÉ")
    assert other.entry_id != folder.entry_id
    assert files.list_entries(tmp_path, OTHER_ROOM) == ([other], None)


def test_sqlite_schema_uses_composite_keys_and_checked_rows(tmp_path: Path) -> None:
    """The database enforces isolation and sibling uniqueness independently of Python."""
    root = files.create_folder(tmp_path, _ALICE, name="root")
    assert stat.S_IMODE((tmp_path / _DB).stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / _DB).parent.stat().st_mode) == 0o700
    with store.database(tmp_path) as conn:
        for pragma, value in [
            ("journal_mode", "delete"),
            ("foreign_keys", 1),
            ("synchronous", 2),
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
        files.create_folder(tmp_path, _ALICE, name="no-op")
    assert exc.value.code == "storage_unavailable"
    with closing(sqlite3.connect(tmp_path / _DB)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 99
        assert conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] == 0


def test_storage_does_not_follow_symlinks(tmp_path: Path) -> None:
    """Neither an index nor a content digest can redirect I/O outside runtime-owned storage."""
    payload = b"xyz"
    entry = files.create_file(tmp_path, _ALICE, name="test", content_bytes=payload)
    blob = _blob(tmp_path, payload)
    assert stat.S_IMODE(blob.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(blob.stat().st_mode) == 0o600
    outside = tmp_path / "unrelated"
    outside.write_bytes(b"bad")
    blob.unlink()
    blob.symlink_to(outside)
    with pytest.raises(RoomAccessUnavailableError):
        files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    with pytest.raises(RoomAccessUnavailableError):
        files.create_file(tmp_path, _ALICE, name="other", content_bytes=payload)
    (tmp_path / _DB).unlink()
    (tmp_path / _DB).symlink_to(outside)
    with pytest.raises(RoomAccessUnavailableError):
        files.get_room_quota(tmp_path, ROOM)
    assert outside.read_bytes() == b"bad"


def test_keyset_pages_follow_deterministic_folder_first_walk(tmp_path: Path) -> None:
    """Folder and recursive pagination resume strictly after the last entry, even if it was removed."""
    zoo = files.create_folder(tmp_path, _ALICE, name="Zoo")
    zebra = files.create_folder(tmp_path, _ALICE, name="Zebra", parent_id=zoo.entry_id)
    files.create_file(tmp_path, _ALICE, name="Leaf", parent_id=zebra.entry_id, content_bytes=b"")
    files.create_file(tmp_path, _ALICE, name="apple", parent_id=zoo.entry_id, content_bytes=b"")
    files.create_folder(tmp_path, _ALICE, name="Zoo2")
    files.create_file(tmp_path, _ALICE, name="a-first-name", content_bytes=b"")
    direct, _ = files.list_entries(tmp_path, ROOM)
    assert [r.path for r in direct] == ["Zoo", "Zoo2", "a-first-name"]
    first, cursor = files.list_entries(tmp_path, ROOM, recursive=True, limit=2)
    assert [r.path for r in first] == ["Zoo", "Zoo/Zebra"]
    second, cursor = files.list_entries(tmp_path, ROOM, recursive=True, cursor=cursor, limit=2)
    assert [r.path for r in second] == ["Zoo/Zebra/Leaf", "Zoo/apple"]
    _trash(tmp_path, second[-1])
    last, cursor = files.list_entries(tmp_path, ROOM, recursive=True, cursor=cursor, limit=2)
    assert cursor is None
    assert [r.path for r in last] == ["Zoo2", "a-first-name"]
    with pytest.raises(InvalidPathError, match="cursor"):
        files.list_entries(tmp_path, ROOM, cursor="not-a-cursor")
    with pytest.raises(InvalidPathError, match="Page limit"):
        files.list_entries(tmp_path, ROOM, limit=101)


def test_versions_etags_and_copy_restore(tmp_path: Path) -> None:
    """A later update or restore cannot change a previously published revision."""
    mime_type = 'text/plain; charset="utf-8"'
    entry = files.create_file(tmp_path, _ALICE, name="memo", content_bytes=b"old", mime_type=mime_type)
    assert entry.etag == f"{entry.entry_id}.1"
    edited = files.update_file(tmp_path, _BOB, entry_id=entry.entry_id, expected_etag=entry.etag, content_bytes=b"NEW")
    with pytest.raises(StaleEtagError) as exc:
        files.restore_version(tmp_path, _ALICE, entry_id=entry.entry_id, version_number=1, expected_etag=entry.etag)
    assert exc.value.extra == {"current_etag": edited.etag, "current_version": 2}
    restored = files.restore_version(
        tmp_path,
        _ALICE,
        entry_id=entry.entry_id,
        version_number=1,
        expected_etag=edited.etag,
    )
    assert restored.etag == f"{entry.entry_id}.3"
    assert restored.created_by == ALICE
    assert restored.updated_by == ALICE
    assert restored.created_at.endswith("Z")
    current_info, current_version, data = files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    assert current_info == restored
    assert data == b"old"
    assert (current_version.version_number, current_version.restored_from_version) == (3, 1)
    assert current_version.mime_type == mime_type
    versions, cursor = files.list_versions(tmp_path, ROOM, entry.entry_id, limit=2)
    assert [v.version_number for v in versions] == [3, 2]
    version_page, cursor = files.list_versions(tmp_path, ROOM, entry.entry_id, cursor=cursor, limit=2)
    assert [v.version_number for v in version_page] == [1]
    assert cursor is None
    _, earlier, earlier_data = files.read_file_bytes(tmp_path, ROOM, entry.entry_id, version_number=2)
    assert (earlier.actor_id, earlier_data) == (BOB, b"NEW")
    assert files.get_room_quota(tmp_path, ROOM).used_bytes == 9
    with pytest.raises(EntryNotFoundError) as missing:
        files.read_file_bytes(tmp_path, ROOM, entry.entry_id, version_number=10**50)
    assert missing.value.code == "version_not_found"


def test_parallel_writers_compare_etag_in_the_write_transaction(tmp_path: Path) -> None:
    """Exactly one of two racing updates can consume the same ETag."""
    first = files.create_file(tmp_path, _ALICE, name="race", content_bytes=b"start")
    barrier = threading.Barrier(2, timeout=5)

    def append(data: bytes) -> EntryInfo | StaleEtagError:
        barrier.wait()
        try:
            return files.update_file(
                tmp_path,
                _ALICE,
                entry_id=first.entry_id,
                expected_etag=first.etag,
                content_bytes=data,
            )
        except StaleEtagError as error:
            return error

    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(append, [b"left", b"right"]))
    errors = [error for error in results if isinstance(error, StaleEtagError)]
    assert len(errors) == 1
    entry, version, content = files.read_file_bytes(tmp_path, ROOM, first.entry_id)
    assert version.version_number == 2
    assert errors[0].extra["current_etag"] == entry.etag
    assert content in {b"left", b"right"}
    assert sum(_blob(tmp_path, payload).exists() for payload in [b"left", b"right"]) == 1


def test_quota_counts_trash_history_and_dedup_logically(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Logical quotas cannot be bypassed by duplicates, trash, restores or empty files."""
    quota = files.get_room_quota(tmp_path, ROOM)
    assert (quota.max_room_bytes, quota.max_entries, quota.max_file_bytes, quota.max_inline_bytes) == (
        MAX_ROOM_BYTES,
        MAX_ENTRIES_PER_ROOM,
        MAX_FILE_BYTES,
        MAX_INLINE_BYTES,
    )
    monkeypatch.setattr(files, "MAX_ROOM_BYTES", 6)
    monkeypatch.setattr(files, "MAX_ENTRIES_PER_ROOM", 2)
    monkeypatch.setattr(files, "MAX_VERSIONS_PER_FILE", 2)
    first = files.create_file(tmp_path, _ALICE, name="one", content_bytes=b"abc")
    second = files.update_file(
        tmp_path,
        _ALICE,
        entry_id=first.entry_id,
        expected_etag=first.etag,
        content_bytes=b"abc",
    )
    with pytest.raises(QuotaExceededError) as versions:
        files.restore_version(tmp_path, _ALICE, entry_id=first.entry_id, expected_etag=second.etag, version_number=1)
    assert versions.value.code == "version_limit_exceeded"
    trash = _trash(tmp_path, second)
    with pytest.raises(QuotaExceededError) as bytes_limit:
        files.create_file(tmp_path, _ALICE, name="two", content_bytes=b"a")
    assert bytes_limit.value.code == "room_quota_exceeded"
    files.create_file(tmp_path, _ALICE, name="two", content_bytes=b"")
    with pytest.raises(QuotaExceededError) as entries:
        files.create_folder(tmp_path, _ALICE, name="folder")
    assert entries.value.code == "entry_limit_exceeded"
    assert files.get_room_quota(tmp_path, OTHER_ROOM).used_bytes == 0
    files.purge_trash(tmp_path, _ALICE, entry_id=trash.entry_id, expected_etag=trash.etag)
    assert files.get_room_quota(tmp_path, ROOM).used_bytes == 0


def test_size_refusals_do_not_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw writes and bounded inline reads have independent ceilings."""
    monkeypatch.setattr(files, "MAX_FILE_BYTES", 3)
    with pytest.raises(FileTooLargeError) as write:
        files.create_file(tmp_path, _ALICE, name="large", content_bytes=b"more")
    assert write.value.code == "file_too_large"
    assert not _blob(tmp_path, b"more").exists()
    entry = files.create_file(tmp_path, _ALICE, name="small", content_bytes=b"yes")
    with pytest.raises(FileTooLargeError) as read:
        files.read_file_bytes(tmp_path, ROOM, entry.entry_id, max_bytes=2)
    assert read.value.code == "inline_content_too_large"


@pytest.mark.parametrize(
    "mime_type",
    ["text/plain; x=" + "a" * MAX_MIME_TYPE_BYTES, "not a type", "text/*", "text/plain\r\n", "text/plain; x=", ""],
)
def test_invalid_media_type_does_not_publish_even_empty_content(tmp_path: Path, mime_type: str) -> None:
    """Content quotas do not exempt empty files from metadata limits on create or update."""
    entry = files.create_file(tmp_path, _ALICE, name="first", content_bytes=b"first")
    with pytest.raises(InvalidMimeTypeError) as create:
        files.create_file(tmp_path, _ALICE, name="invalid", content_bytes=b"", mime_type=mime_type)
    assert create.value.code == "invalid_mime_type"
    with pytest.raises(InvalidMimeTypeError):
        files.update_file(
            tmp_path,
            _ALICE,
            entry_id=entry.entry_id,
            expected_etag=entry.etag,
            content_bytes=b"",
            mime_type=mime_type,
        )
    assert not _blob(tmp_path, b"").exists()
    assert files.list_entries(tmp_path, ROOM) == ([entry], None)


def test_move_etags_cycle_and_explicit_root(tmp_path: Path) -> None:
    """Child changes invalidate affected folder ETags; a folder cannot become its own ancestor."""
    folder = files.create_folder(tmp_path, _ALICE, name="folder")
    inner = files.create_folder(tmp_path, _ALICE, name="inner", parent_id=folder.entry_id)
    refreshed = files.get_entry(tmp_path, ROOM, folder.entry_id)
    assert refreshed.etag != folder.etag
    with pytest.raises(StaleEtagError):
        files.move_entry(tmp_path, _ALICE, entry_id=folder.entry_id, expected_etag=folder.etag, new_name="rename")
    with pytest.raises(InvalidMoveError, match="own subtree"):
        files.move_entry(
            tmp_path,
            _ALICE,
            entry_id=folder.entry_id,
            expected_etag=refreshed.etag,
            new_parent_id=inner.entry_id,
        )
    renamed = files.move_entry(tmp_path, _BOB, entry_id=inner.entry_id, expected_etag=inner.etag, new_name="INNER")
    assert renamed.path == "folder/INNER"
    assert renamed.updated_by == BOB
    parent_after_rename = files.get_entry(tmp_path, ROOM, folder.entry_id)
    assert parent_after_rename.etag != refreshed.etag
    moved = files.move_entry(tmp_path, _ALICE, entry_id=inner.entry_id, expected_etag=renamed.etag, new_parent_id=None)
    assert moved.path == "INNER"
    assert moved.parent_id is None
    assert moved.etag != renamed.etag
    assert files.get_entry(tmp_path, ROOM, folder.entry_id).etag != parent_after_rename.etag
    dead = _trash(tmp_path, folder)
    with pytest.raises(InvalidMoveError, match="live folder"):
        files.move_entry(
            tmp_path,
            _ALICE,
            entry_id=moved.entry_id,
            expected_etag=moved.etag,
            new_parent_id=dead.entry_id,
        )


@pytest.mark.parametrize(("limit", "value"), [("MAX_TREE_DEPTH", 3), ("MAX_PATH_BYTES", 11)])
def test_move_and_trash_restore_check_full_descendant_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
    value: int,
) -> None:
    """The destination root may fit while a grandchild exceeds limits; the whole change is refused."""
    monkeypatch.setattr(files, limit, value)
    top = files.create_folder(tmp_path, _ALICE, name="aa")
    inner = files.create_folder(tmp_path, _ALICE, name="bb", parent_id=top.entry_id)
    child = files.create_file(tmp_path, _ALICE, name="cc", parent_id=inner.entry_id, content_bytes=b"0")
    dest = files.create_folder(tmp_path, _ALICE, name="ddddd")
    current = files.get_entry(tmp_path, ROOM, top.entry_id)
    with pytest.raises(InvalidPathError):
        files.move_entry(
            tmp_path,
            _ALICE,
            entry_id=top.entry_id,
            expected_etag=current.etag,
            new_parent_id=dest.entry_id,
        )
    assert files.get_entry(tmp_path, ROOM, child.entry_id).path == "aa/bb/cc"
    dead = _trash(tmp_path, top)
    with pytest.raises(InvalidPathError):
        files.restore_trash(tmp_path, _ALICE, entry_id=top.entry_id, expected_etag=dead.etag, parent_id=dest.entry_id)
    assert files.list_trash(tmp_path, _ALICE) == ([dead], None)


def test_detached_subtrees_restore_deterministically_or_to_a_new_destination(tmp_path: Path) -> None:
    """A nested trash root survives its old parent's purge and can be restored elsewhere."""
    folder = files.create_folder(tmp_path, _ALICE, name="Notes")
    a = files.create_file(tmp_path, _ALICE, name="Report.pdf", parent_id=folder.entry_id, content_bytes=b"x")
    dead = _trash(tmp_path, a)
    assert dead.original_path == "Notes/Report.pdf"
    assert dead.original_parent_id == folder.entry_id
    for name in ["report.PDF", "REPORT (RESTORED).pdf"]:
        files.create_file(tmp_path, _ALICE, name=name, parent_id=folder.entry_id, content_bytes=b"")
    with pytest.raises(NameConflictError) as exc:
        files.restore_trash(tmp_path, _ALICE, entry_id=a.entry_id, expected_etag=dead.etag)
    assert exc.value.extra == {"suggested_name": "Report (restored 2).pdf"}
    renamed = files.restore_trash(tmp_path, _ALICE, entry_id=a.entry_id, expected_etag=dead.etag, on_conflict="rename")
    assert renamed.path == "Notes/Report (restored 2).pdf"
    assert renamed.etag != dead.etag
    dead = _trash(tmp_path, renamed)
    parent_trash = _trash(tmp_path, folder)
    files.purge_trash(tmp_path, _ALICE, entry_id=folder.entry_id, expected_etag=parent_trash.etag)
    with pytest.raises(InvalidMoveError) as missing:
        files.restore_trash(tmp_path, _ALICE, entry_id=a.entry_id, expected_etag=dead.etag)
    assert missing.value.code == "restore_parent_missing"
    restored = files.restore_trash(
        tmp_path,
        _ALICE,
        entry_id=a.entry_id,
        expected_etag=dead.etag,
        parent_id=None,
        name="report.pdf",
    )
    assert restored.path == "report.pdf"
    assert files.read_file_bytes(tmp_path, ROOM, a.entry_id)[2] == b"x"


def test_trash_purge_permission_and_usage_cover_every_child_and_version(tmp_path: Path) -> None:
    """A subtree creator cannot permanently delete another actor's child, but a moderator can."""
    root = files.create_folder(tmp_path, _ALICE, name="shared folder")
    child = files.create_file(tmp_path, _BOB, name="note", parent_id=root.entry_id, content_bytes=b"abc")
    files.update_file(tmp_path, _ALICE, entry_id=child.entry_id, expected_etag=child.etag, content_bytes=b"d")
    trashed = _trash(tmp_path, root)
    assert (trashed.item_count, trashed.total_bytes, trashed.can_purge) == (2, 4, False)
    assert files.list_entries(tmp_path, ROOM) == ([], None)
    with pytest.raises(EntryNotFoundError):
        files.read_file_bytes(tmp_path, ROOM, child.entry_id)
    with pytest.raises(EntryNotFoundError, match="not found") as missing:
        files.purge_trash(tmp_path, _MOD, entry_id=child.entry_id, expected_etag=trashed.etag)
    assert missing.value.code == "trash_not_found"
    assert not files.list_trash(tmp_path, _BOB)[0][0].can_purge
    assert files.list_trash(tmp_path, _MOD)[0][0].can_purge
    with pytest.raises(RoomAccessForbiddenError) as blocked:
        files.purge_trash(tmp_path, _ALICE, entry_id=root.entry_id, expected_etag=trashed.etag)
    assert blocked.value.code == "purge_forbidden"
    with pytest.raises(StaleEtagError):
        files.purge_trash(tmp_path, _MOD, entry_id=root.entry_id, expected_etag=child.etag)
    files.purge_trash(tmp_path, _MOD, entry_id=root.entry_id, expected_etag=trashed.etag)
    assert files.get_room_quota(tmp_path, ROOM).entry_count == 0
    assert not _blob(tmp_path, b"abc").exists()
    assert not _blob(tmp_path, b"d").exists()


def test_trash_keyset_pages_break_timestamp_ties(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Equal deletion times do not skip or repeat roots between pages."""
    monkeypatch.setattr(store, "timestamp_ms", lambda: 42)
    roots = [_trash(tmp_path, files.create_folder(tmp_path, _ALICE, name=name)) for name in ("a", "b", "c")]
    page, cursor = files.list_trash(tmp_path, _ALICE, limit=2)
    last, end = files.list_trash(tmp_path, _ALICE, limit=2, cursor=cursor)
    assert len(page) == 2
    assert len(last) == 1
    assert end is None
    assert page + last == sorted(roots, key=lambda r: r.entry_id, reverse=True)


def test_failed_metadata_commit_leaves_only_collectible_blob_and_rolls_back_parents(tmp_path: Path) -> None:
    """A failed SQLite write can orphan durable bytes but never expose partial metadata or create parents."""
    files.get_room_quota(tmp_path, ROOM)
    with store.database(tmp_path) as conn:
        conn.execute("""CREATE TRIGGER fail_version BEFORE INSERT ON versions
                        BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(RoomAccessUnavailableError):
        files.write_file_at_path(
            tmp_path,
            _ALICE,
            path="one/two/file",
            content_bytes=b"uncommitted",
            expected_etag=None,
            mime_type=None,
            create_parents=True,
        )
    orphan = _blob(tmp_path, b"uncommitted")
    assert orphan.read_bytes() == b"uncommitted"
    assert files.get_room_quota(tmp_path, ROOM).entry_count == 0
    assert store.purge_expired_trash(tmp_path) == 0
    assert orphan.exists()
    assert store.purge_expired_trash(tmp_path, now_ms=store.timestamp_ms() + 3600_001) == 0
    assert not orphan.exists()


def test_blob_publication_failure_rolls_back_existing_etag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A write or fsync failure may not replace the current revision or consume its ETag."""
    entry = files.create_file(tmp_path, _ALICE, name="stable", content_bytes=b"old")

    def fail(*_args: object) -> None:
        msg = "injected I/O error"
        raise OSError(msg)

    monkeypatch.setattr(store, "publish_blob", fail)
    with pytest.raises(RoomAccessUnavailableError):
        files.update_file(tmp_path, _ALICE, entry_id=entry.entry_id, expected_etag=entry.etag, content_bytes=b"new")
    latest, _, payload = files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    assert latest == entry
    assert payload == b"old"


def test_maintenance_batches_expired_roots_and_sweeps_only_old_unreferenced_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live, shared and not-yet-expired references survive, as do young temp files."""
    fresh = tmp_path / "never-used"
    assert store.purge_expired_trash(fresh) == 0
    assert not fresh.exists()
    now = store.timestamp_ms()
    boundary = now - store.TRASH_RETENTION_MS
    kept_data, expired_data = b"cross-room", b"expired"
    monkeypatch.setattr(store, "timestamp_ms", lambda: boundary - 1)
    for name, content in [("shared", kept_data), ("expire", expired_data)]:
        _trash(tmp_path, files.create_file(tmp_path, _ALICE, name=name, content_bytes=content))
    files.create_file(tmp_path, _OTHER, name="keep", content_bytes=kept_data)
    monkeypatch.setattr(store, "timestamp_ms", lambda: boundary)
    boundary_root = _trash(tmp_path, files.create_folder(tmp_path, _ALICE, name="not expired"))
    shard = _blob(tmp_path, kept_data).parent
    old = shard / f".mindroom-{'a' * 32}.tmp"
    young = shard / f".mindroom-{'b' * 32}.tmp"
    for path, mtime in ((old, now - 3600_001), (young, now - 3599_000), (_blob(tmp_path, kept_data), now - 3600_001)):
        path.touch()
        os.utime(path, ns=(mtime * 1_000_000,) * 2)
    assert store.purge_expired_trash(tmp_path, now_ms=now, batch_limit=1) == 2
    assert files.list_trash(tmp_path, _ALICE) == ([boundary_root], None)
    assert not old.exists()
    assert young.exists()
    assert _blob(tmp_path, kept_data).read_bytes() == kept_data
    assert not _blob(tmp_path, expired_data).exists()


def test_orphan_sweep_bounds_inspections_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Noise counts toward the scan budget but does not starve a valid orphan later in the scan."""
    files.get_room_quota(tmp_path, ROOM)
    orphan = _blob(tmp_path, b"orphan")
    orphan.parent.mkdir(parents=True)
    orphan.touch()
    (orphan.parent / "noise").touch()
    now = store.timestamp_ms() + 3600_001
    original = store._orphan_entries
    inspected: list[str] = []

    def track(root: Path) -> Generator[tuple[int, str, str]]:
        with closing(original(root)) as entries:
            for entry in entries:
                inspected.append(entry[2])
                yield entry

    monkeypatch.setattr(store, "_orphan_entries", track)
    monkeypatch.setattr(store, "_ORPHAN_SCAN_LIMIT", 1)
    with closing(store.OrphanSweep()) as sweep:
        assert store.purge_expired_trash(tmp_path, now_ms=now, sweep=sweep) == 0
        assert len(inspected) == 1
        assert store.purge_expired_trash(tmp_path, now_ms=now, sweep=sweep) == 0
        assert sorted(inspected) == sorted(["noise", orphan.name])
    assert not orphan.exists()
    assert (orphan.parent / "noise").exists()


def test_open_fd_pins_bytes_across_concurrent_trash_and_purge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DELETE journaling makes a writer wait until a metadata reader pins the blob; unlink cannot break the FD."""
    payload = b"pinned"
    entry = files.create_file(tmp_path, _ALICE, name="download", content_bytes=payload)
    reader_in_open, may_open, writer_trash_started = threading.Event(), threading.Event(), threading.Event()
    open_blob, stamp = store.open_blob, store.timestamp_ms

    def gated_open(root: Path, digest: str, size: int) -> int:
        reader_in_open.set()
        assert may_open.wait(timeout=5)
        return open_blob(root, digest, size)

    def signal_trash() -> int:
        writer_trash_started.set()
        return stamp()

    def purge() -> None:
        root = _trash(tmp_path, entry)
        files.purge_trash(tmp_path, _ALICE, entry_id=root.entry_id, expected_etag=root.etag)

    monkeypatch.setattr(store, "open_blob", gated_open)
    monkeypatch.setattr(store, "timestamp_ms", signal_trash)
    with ThreadPoolExecutor(2) as executor:
        reader = executor.submit(files.open_file_blob, tmp_path, ROOM, entry.entry_id)
        try:
            assert reader_in_open.wait(timeout=5)
            writer = executor.submit(purge)
            assert writer_trash_started.wait(timeout=5)
            assert not writer.done()
            assert _blob(tmp_path, payload).exists()
        finally:
            may_open.set()
        _, _, fd = reader.result(timeout=5)
        try:
            writer.result(timeout=5)
            assert not _blob(tmp_path, payload).exists()
            assert os.read(fd, len(payload)) == payload
        finally:
            os.close(fd)
