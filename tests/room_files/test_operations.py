"""Live tree, ETag, revision, and isolation behavior against real SQLite."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from mindroom.room_files import operations as files
from mindroom.room_files.models import (
    MAX_MIME_TYPE_BYTES,
    EntryNotFoundError,
    FileTooLargeError,
    InvalidMimeTypeError,
    InvalidMoveError,
    InvalidPathError,
    NameConflictError,
    RoomAccessUnavailableError,
    RoomFilesError,
    StaleEtagError,
    normalize_name,
    split_virtual_path,
)
from tests.room_files.support import (
    ALICE,
    ALICE_WRITER,
    BOB,
    BOB_WRITER,
    OTHER_ROOM,
    OTHER_WRITER,
    ROOM,
    blob_path,
    trash_latest,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.room_files.models import EntryInfo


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
    folder = files.create_folder(tmp_path, ALICE_WRITER, name="Cafe\u0301")
    first = files.create_file(tmp_path, ALICE_WRITER, name="Straße", content_bytes=b"abc", parent_id=folder.entry_id)
    assert first.path == "Café/Straße"
    assert files.resolve_path(tmp_path, ROOM, "CAFE\u0301/STRASSE") == first
    with pytest.raises(NameConflictError):
        files.create_folder(tmp_path, ALICE_WRITER, name="STRASSE", parent_id=folder.entry_id)
    with pytest.raises(EntryNotFoundError):
        files.create_file(tmp_path, OTHER_WRITER, name="copy", content_bytes=b"abc", parent_id=folder.entry_id)
    with pytest.raises(EntryNotFoundError):
        files.open_file_blob(tmp_path, OTHER_ROOM, first.entry_id)
    other = files.create_folder(tmp_path, OTHER_WRITER, name="CAFÉ")
    assert other.entry_id != folder.entry_id
    assert files.list_entries(tmp_path, OTHER_ROOM) == ([other], None)


def test_updating_folder_content_returns_kind_conflict(tmp_path: Path) -> None:
    """An existing folder is not a missing file version and cannot acquire content."""
    folder = files.create_folder(tmp_path, ALICE_WRITER, name="folder")
    with pytest.raises(RoomFilesError) as exc:
        files.update_file(
            tmp_path,
            ALICE_WRITER,
            entry_id=folder.entry_id,
            expected_etag=folder.etag,
            content_bytes=b"content",
        )
    assert (exc.value.status_code, exc.value.code) == (409, "not_a_file")
    assert files.resolve_path(tmp_path, ROOM, "folder") == folder


def test_keyset_pages_follow_deterministic_folder_first_walk(tmp_path: Path) -> None:
    """Folder and recursive pagination resume strictly after the last entry, even if it was removed."""
    zoo = files.create_folder(tmp_path, ALICE_WRITER, name="Zoo")
    zebra = files.create_folder(tmp_path, ALICE_WRITER, name="Zebra", parent_id=zoo.entry_id)
    files.create_file(tmp_path, ALICE_WRITER, name="Leaf", parent_id=zebra.entry_id, content_bytes=b"")
    files.create_file(tmp_path, ALICE_WRITER, name="apple", parent_id=zoo.entry_id, content_bytes=b"")
    files.create_folder(tmp_path, ALICE_WRITER, name="Zoo2")
    files.create_file(tmp_path, ALICE_WRITER, name="a-first-name", content_bytes=b"")
    direct, _ = files.list_entries(tmp_path, ROOM)
    assert [r.path for r in direct] == ["Zoo", "Zoo2", "a-first-name"]
    first, cursor = files.list_entries(tmp_path, ROOM, recursive=True, limit=2)
    assert [r.path for r in first] == ["Zoo", "Zoo/Zebra"]
    second, cursor = files.list_entries(tmp_path, ROOM, recursive=True, cursor=cursor, limit=2)
    assert [r.path for r in second] == ["Zoo/Zebra/Leaf", "Zoo/apple"]
    scoped, scoped_cursor = files.list_entries(tmp_path, ROOM, parent_id=zoo.entry_id, recursive=True, limit=2)
    assert [r.path for r in scoped] == ["Zoo/Zebra", "Zoo/Zebra/Leaf"]
    scoped, scoped_cursor = files.list_entries(
        tmp_path,
        ROOM,
        parent_id=zoo.entry_id,
        recursive=True,
        cursor=scoped_cursor,
        limit=2,
    )
    assert [r.path for r in scoped] == ["Zoo/apple"]
    assert scoped_cursor is None
    trash_latest(tmp_path, second[-1])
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
    entry = files.create_file(tmp_path, ALICE_WRITER, name="memo", content_bytes=b"old", mime_type=mime_type)
    assert entry.etag == f"{entry.entry_id}.1"
    edited = files.update_file(
        tmp_path,
        BOB_WRITER,
        entry_id=entry.entry_id,
        expected_etag=entry.etag,
        content_bytes=b"NEW",
    )
    with pytest.raises(StaleEtagError) as exc:
        files.restore_version(
            tmp_path,
            ALICE_WRITER,
            entry_id=entry.entry_id,
            version_number=1,
            expected_etag=entry.etag,
        )
    assert exc.value.extra == {"current_etag": edited.etag, "current_version": 2}
    restored = files.restore_version(
        tmp_path,
        ALICE_WRITER,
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


@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_restore_version_rejects_unreadable_source(tmp_path: Path, damage: str) -> None:
    """An unusable historical blob must not replace a readable current revision."""
    entry = files.create_file(tmp_path, ALICE_WRITER, name="note", content_bytes=b"old")
    current = files.update_file(
        tmp_path,
        ALICE_WRITER,
        entry_id=entry.entry_id,
        expected_etag=entry.etag,
        content_bytes=b"new",
    )
    blob = blob_path(tmp_path, b"old")
    if damage == "missing":
        blob.unlink()
    else:
        blob.write_bytes(b"o")

    with pytest.raises(RoomAccessUnavailableError) as exc:
        files.restore_version(
            tmp_path,
            ALICE_WRITER,
            entry_id=entry.entry_id,
            version_number=1,
            expected_etag=current.etag,
        )
    assert exc.value.code == "storage_unavailable"
    info, version, data = files.read_file_bytes(tmp_path, ROOM, entry.entry_id)
    assert (info, version.version_number, data) == (current, 2, b"new")


def test_parallel_writers_compare_etag_in_the_write_transaction(tmp_path: Path) -> None:
    """Exactly one of two racing updates can consume the same ETag."""
    first = files.create_file(tmp_path, ALICE_WRITER, name="race", content_bytes=b"start")
    barrier = threading.Barrier(2, timeout=5)

    def append(data: bytes) -> EntryInfo | StaleEtagError:
        barrier.wait()
        try:
            return files.update_file(
                tmp_path,
                ALICE_WRITER,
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
    assert sum(blob_path(tmp_path, payload).exists() for payload in [b"left", b"right"]) == 1


def test_size_refusals_do_not_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Raw writes and bounded inline reads have independent ceilings."""
    monkeypatch.setattr(files, "MAX_FILE_BYTES", 3)
    with pytest.raises(FileTooLargeError) as write:
        files.create_file(tmp_path, ALICE_WRITER, name="large", content_bytes=b"more")
    assert write.value.code == "file_too_large"
    assert not blob_path(tmp_path, b"more").exists()
    entry = files.create_file(tmp_path, ALICE_WRITER, name="small", content_bytes=b"yes")
    with pytest.raises(FileTooLargeError) as read:
        files.read_file_bytes(tmp_path, ROOM, entry.entry_id, max_bytes=2)
    assert read.value.code == "inline_content_too_large"


@pytest.mark.parametrize(
    "mime_type",
    ["text/plain; x=" + "a" * MAX_MIME_TYPE_BYTES, "not a type", "text/*", "text/plain\r\n", "text/plain; x=", ""],
)
def test_invalid_media_type_does_not_publish_even_empty_content(tmp_path: Path, mime_type: str) -> None:
    """Content quotas do not exempt empty files from metadata limits on create or update."""
    entry = files.create_file(tmp_path, ALICE_WRITER, name="first", content_bytes=b"first")
    with pytest.raises(InvalidMimeTypeError) as create:
        files.create_file(tmp_path, ALICE_WRITER, name="invalid", content_bytes=b"", mime_type=mime_type)
    assert create.value.code == "invalid_mime_type"
    with pytest.raises(InvalidMimeTypeError):
        files.update_file(
            tmp_path,
            ALICE_WRITER,
            entry_id=entry.entry_id,
            expected_etag=entry.etag,
            content_bytes=b"",
            mime_type=mime_type,
        )
    assert not blob_path(tmp_path, b"").exists()
    assert files.list_entries(tmp_path, ROOM) == ([entry], None)


def test_move_etags_cycle_and_explicit_root(tmp_path: Path) -> None:
    """Child changes invalidate affected folder ETags; a folder cannot become its own ancestor."""
    folder = files.create_folder(tmp_path, ALICE_WRITER, name="folder")
    inner = files.create_folder(tmp_path, ALICE_WRITER, name="inner", parent_id=folder.entry_id)
    refreshed = files.get_entry(tmp_path, ROOM, folder.entry_id)
    assert refreshed.etag != folder.etag
    with pytest.raises(StaleEtagError):
        files.move_entry(tmp_path, ALICE_WRITER, entry_id=folder.entry_id, expected_etag=folder.etag, new_name="rename")
    with pytest.raises(InvalidMoveError, match="own subtree"):
        files.move_entry(
            tmp_path,
            ALICE_WRITER,
            entry_id=folder.entry_id,
            expected_etag=refreshed.etag,
            new_parent_id=inner.entry_id,
        )
    renamed = files.move_entry(
        tmp_path,
        BOB_WRITER,
        entry_id=inner.entry_id,
        expected_etag=inner.etag,
        new_name="INNER",
    )
    assert renamed.path == "folder/INNER"
    assert renamed.updated_by == BOB
    parent_after_rename = files.get_entry(tmp_path, ROOM, folder.entry_id)
    assert parent_after_rename.etag != refreshed.etag
    moved = files.move_entry(
        tmp_path,
        ALICE_WRITER,
        entry_id=inner.entry_id,
        expected_etag=renamed.etag,
        new_parent_id=None,
    )
    assert moved.path == "INNER"
    assert moved.parent_id is None
    assert moved.etag != renamed.etag
    assert files.get_entry(tmp_path, ROOM, folder.entry_id).etag != parent_after_rename.etag
    dead = trash_latest(tmp_path, folder)
    with pytest.raises(InvalidMoveError, match="live folder"):
        files.move_entry(
            tmp_path,
            ALICE_WRITER,
            entry_id=moved.entry_id,
            expected_etag=moved.etag,
            new_parent_id=dead.entry_id,
        )
