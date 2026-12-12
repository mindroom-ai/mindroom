"""Room-file trash, restore, purge, and reference lifetime against real SQLite."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING

import pytest

from mindroom.room_files import operations as files
from mindroom.room_files import store, trash, tree
from mindroom.room_files.access import authorize_room_access
from mindroom.room_files.models import (
    MAX_ENTRIES_PER_ROOM,
    MAX_FILE_BYTES,
    MAX_INLINE_BYTES,
    MAX_ROOM_BYTES,
    EntryNotFoundError,
    InvalidMoveError,
    InvalidPathError,
    NameConflictError,
    QuotaExceededError,
    RoomAccess,
    RoomAccessForbiddenError,
    StaleEtagError,
)
from tests.room_files.support import (
    ALICE_WRITER,
    BOB_WRITER,
    OTHER_ROOM,
    OTHER_WRITER,
    ROOM,
    blob_path,
    plaintext,
    trash_latest,
)

if TYPE_CHECKING:
    from pathlib import Path

_MOD = RoomAccess(ROOM, "@mod:example.org", False, True)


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
    first = files.create_file(tmp_path, ALICE_WRITER, name="one", content_bytes=b"abc")
    second = files.update_file(
        tmp_path,
        ALICE_WRITER,
        entry_id=first.entry_id,
        expected_etag=first.etag,
        content_bytes=b"abc",
    )
    with pytest.raises(QuotaExceededError) as versions:
        files.restore_version(
            tmp_path,
            ALICE_WRITER,
            entry_id=first.entry_id,
            expected_etag=second.etag,
            version_number=1,
        )
    assert versions.value.code == "version_limit_exceeded"
    trashed = trash_latest(tmp_path, second)
    with pytest.raises(QuotaExceededError) as bytes_limit:
        files.create_file(tmp_path, ALICE_WRITER, name="two", content_bytes=b"a")
    assert bytes_limit.value.code == "room_quota_exceeded"
    files.create_file(tmp_path, ALICE_WRITER, name="two", content_bytes=b"")
    with pytest.raises(QuotaExceededError) as entries:
        files.create_folder(tmp_path, ALICE_WRITER, name="folder")
    assert entries.value.code == "entry_limit_exceeded"
    assert files.get_room_quota(tmp_path, OTHER_ROOM).used_bytes == 0
    trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=trashed.entry_id, expected_etag=trashed.etag)
    assert files.get_room_quota(tmp_path, ROOM).used_bytes == 0


@pytest.mark.parametrize(("limit", "value"), [("MAX_TREE_DEPTH", 3), ("MAX_PATH_BYTES", 11)])
def test_move_and_trash_restore_check_full_descendant_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    limit: str,
    value: int,
) -> None:
    """The destination root may fit while a grandchild exceeds limits; the whole change is refused."""
    monkeypatch.setattr(tree, limit, value)
    top = files.create_folder(tmp_path, ALICE_WRITER, name="aa")
    inner = files.create_folder(tmp_path, ALICE_WRITER, name="bb", parent_id=top.entry_id)
    child = files.create_file(tmp_path, ALICE_WRITER, name="cc", parent_id=inner.entry_id, content_bytes=b"0")
    dest = files.create_folder(tmp_path, ALICE_WRITER, name="ddddd")
    current = files.get_entry(tmp_path, ROOM, top.entry_id)
    with pytest.raises(InvalidPathError):
        files.move_entry(
            tmp_path,
            ALICE_WRITER,
            entry_id=top.entry_id,
            expected_etag=current.etag,
            new_parent_id=dest.entry_id,
        )
    assert files.get_entry(tmp_path, ROOM, child.entry_id).path == "aa/bb/cc"
    dead = trash_latest(tmp_path, top)
    with pytest.raises(InvalidPathError):
        trash.restore_trash(
            tmp_path,
            ALICE_WRITER,
            entry_id=top.entry_id,
            expected_etag=dead.etag,
            parent_id=dest.entry_id,
        )
    assert trash.list_trash(tmp_path, ALICE_WRITER) == ([dead], None)


def test_detached_subtrees_restore_deterministically_or_to_a_new_destination(tmp_path: Path) -> None:
    """A nested trash root survives its old parent's purge and can be restored elsewhere."""
    folder = files.create_folder(tmp_path, ALICE_WRITER, name="Notes")
    a = files.create_file(tmp_path, ALICE_WRITER, name="Report.pdf", parent_id=folder.entry_id, content_bytes=b"x")
    dead = trash_latest(tmp_path, a)
    assert dead.original_path == "Notes/Report.pdf"
    assert dead.original_parent_id == folder.entry_id
    for name in ["report.PDF", "REPORT (RESTORED).pdf"]:
        files.create_file(tmp_path, ALICE_WRITER, name=name, parent_id=folder.entry_id, content_bytes=b"")
    with pytest.raises(NameConflictError) as exc:
        trash.restore_trash(tmp_path, ALICE_WRITER, entry_id=a.entry_id, expected_etag=dead.etag)
    assert exc.value.extra == {"suggested_name": "Report (restored 2).pdf"}
    renamed = trash.restore_trash(
        tmp_path,
        ALICE_WRITER,
        entry_id=a.entry_id,
        expected_etag=dead.etag,
        on_conflict="rename",
    )
    assert renamed.path == "Notes/Report (restored 2).pdf"
    assert renamed.etag != dead.etag
    dead = trash_latest(tmp_path, renamed)
    parent_trash = trash_latest(tmp_path, folder)
    trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=folder.entry_id, expected_etag=parent_trash.etag)
    with pytest.raises(InvalidMoveError) as missing:
        trash.restore_trash(tmp_path, ALICE_WRITER, entry_id=a.entry_id, expected_etag=dead.etag)
    assert missing.value.code == "restore_parent_missing"
    restored = trash.restore_trash(
        tmp_path,
        ALICE_WRITER,
        entry_id=a.entry_id,
        expected_etag=dead.etag,
        parent_id=None,
        name="report.pdf",
    )
    assert restored.path == "report.pdf"
    assert files.read_file_bytes(tmp_path, ROOM, a.entry_id)[2] == b"x"


def test_restore_trash_name_conflict_when_no_suggestion_fits(tmp_path: Path) -> None:
    """A colliding path that already uses all 1024 bytes is still a name conflict."""
    parent_id = None
    for _ in range(4):
        parent_id = files.create_folder(tmp_path, ALICE_WRITER, name="d" * 254, parent_id=parent_id).entry_id
    entry = files.create_file(tmp_path, ALICE_WRITER, name="note", parent_id=parent_id, content_bytes=b"old")
    dead = trash_latest(tmp_path, entry)
    files.create_file(tmp_path, ALICE_WRITER, name="note", parent_id=parent_id, content_bytes=b"new")

    with pytest.raises(NameConflictError) as conflict:
        trash.restore_trash(tmp_path, ALICE_WRITER, entry_id=dead.entry_id, expected_etag=dead.etag, on_conflict="fail")
    assert (conflict.value.status_code, conflict.value.code, conflict.value.extra) == (409, "name_conflict", {})
    with pytest.raises(InvalidPathError) as invalid:
        trash.restore_trash(
            tmp_path,
            ALICE_WRITER,
            entry_id=dead.entry_id,
            expected_etag=dead.etag,
            on_conflict="rename",
        )
    assert invalid.value.code == "invalid_path"
    assert trash.list_trash(tmp_path, ALICE_WRITER) == ([dead], None)


def test_trash_purge_permission_and_usage_cover_every_child_and_version(tmp_path: Path) -> None:
    """A subtree creator cannot permanently delete another actor's child, but a moderator can."""
    root = files.create_folder(tmp_path, ALICE_WRITER, name="shared folder")
    child = files.create_file(tmp_path, BOB_WRITER, name="note", parent_id=root.entry_id, content_bytes=b"abc")
    files.update_file(tmp_path, ALICE_WRITER, entry_id=child.entry_id, expected_etag=child.etag, content_bytes=b"d")
    trashed = trash_latest(tmp_path, root)
    assert (trashed.item_count, trashed.total_bytes, trashed.can_purge) == (2, 4, False)
    assert files.list_entries(tmp_path, ROOM) == ([], None)
    with pytest.raises(EntryNotFoundError):
        files.read_file_bytes(tmp_path, ROOM, child.entry_id)
    with pytest.raises(EntryNotFoundError, match="not found") as missing:
        trash.purge_trash(tmp_path, _MOD, entry_id=child.entry_id, expected_etag=trashed.etag)
    assert missing.value.code == "trash_not_found"
    assert not trash.list_trash(tmp_path, BOB_WRITER)[0][0].can_purge
    assert trash.list_trash(tmp_path, _MOD)[0][0].can_purge
    with pytest.raises(RoomAccessForbiddenError) as blocked:
        trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=root.entry_id, expected_etag=trashed.etag)
    assert blocked.value.code == "purge_forbidden"
    with pytest.raises(StaleEtagError):
        trash.purge_trash(tmp_path, _MOD, entry_id=root.entry_id, expected_etag=child.etag)
    trash.purge_trash(tmp_path, _MOD, entry_id=root.entry_id, expected_etag=trashed.etag)
    assert files.get_room_quota(tmp_path, ROOM).entry_count == 0
    assert not blob_path(tmp_path, b"abc").exists()
    assert not blob_path(tmp_path, b"d").exists()


@pytest.mark.parametrize("in_folder", [False, True], ids=["file", "folder"])
def test_purge_requires_moderator_for_another_actors_revision(tmp_path: Path, in_folder: bool) -> None:
    """An older revision by another actor blocks purge of the file or its enclosing folder."""
    folder = files.create_folder(tmp_path, ALICE_WRITER, name="folder") if in_folder else None
    entry = files.create_file(
        tmp_path,
        ALICE_WRITER,
        name="note",
        parent_id=folder.entry_id if folder else None,
        content_bytes=b"v1",
    )
    second = files.update_file(
        tmp_path,
        BOB_WRITER,
        entry_id=entry.entry_id,
        expected_etag=entry.etag,
        content_bytes=b"v2",
    )
    files.update_file(tmp_path, ALICE_WRITER, entry_id=entry.entry_id, expected_etag=second.etag, content_bytes=b"v3")
    dead = trash_latest(tmp_path, folder or entry)

    assert not trash.list_trash(tmp_path, ALICE_WRITER)[0][0].can_purge
    with pytest.raises(RoomAccessForbiddenError) as blocked:
        trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=dead.entry_id, expected_etag=dead.etag)
    assert blocked.value.code == "purge_forbidden"

    mod_id = _MOD.actor_id
    moderator = authorize_room_access(ROOM, mod_id, {mod_id: object()}, plaintext(power={"users": {mod_id: 50}}))
    assert trash.list_trash(tmp_path, moderator)[0][0].can_purge
    trash.purge_trash(tmp_path, moderator, entry_id=dead.entry_id, expected_etag=dead.etag)
    assert trash.list_trash(tmp_path, moderator) == ([], None)


def test_purge_succeeds_when_post_commit_blob_cleanup_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deferred blob reclamation does not turn a committed purge into an error."""
    entry = files.create_file(tmp_path, ALICE_WRITER, name="note", content_bytes=b"data")
    dead = trash_latest(tmp_path, entry)

    def fail_cleanup(*_args: object) -> None:
        raise store.storage_unavailable()

    monkeypatch.setattr(store, "collect_blobs", fail_cleanup)
    trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=dead.entry_id, expected_etag=dead.etag)
    assert trash.list_trash(tmp_path, ALICE_WRITER) == ([], None)


def test_trash_keyset_pages_break_timestamp_ties(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Equal deletion times do not skip or repeat roots between pages."""
    monkeypatch.setattr(store, "timestamp_ms", lambda: 42)
    roots = [trash_latest(tmp_path, files.create_folder(tmp_path, ALICE_WRITER, name=name)) for name in ("a", "b", "c")]
    page, cursor = trash.list_trash(tmp_path, ALICE_WRITER, limit=2)
    last, end = trash.list_trash(tmp_path, ALICE_WRITER, limit=2, cursor=cursor)
    assert len(page) == 2
    assert len(last) == 1
    assert end is None
    assert page + last == sorted(roots, key=lambda r: r.entry_id, reverse=True)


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
        trash_latest(tmp_path, files.create_file(tmp_path, ALICE_WRITER, name=name, content_bytes=content))
    files.create_file(tmp_path, OTHER_WRITER, name="keep", content_bytes=kept_data)
    monkeypatch.setattr(store, "timestamp_ms", lambda: boundary)
    boundary_root = trash_latest(tmp_path, files.create_folder(tmp_path, ALICE_WRITER, name="not expired"))
    shard = blob_path(tmp_path, kept_data).parent
    old = shard / f".mindroom-{'a' * 32}.tmp"
    young = shard / f".mindroom-{'b' * 32}.tmp"
    for path, mtime in (
        (old, now - 3600_001),
        (young, now - 3599_000),
        (blob_path(tmp_path, kept_data), now - 3600_001),
    ):
        path.touch()
        os.utime(path, ns=(mtime * 1_000_000,) * 2)
    assert store.purge_expired_trash(tmp_path, now_ms=now, batch_limit=1) == 2
    assert trash.list_trash(tmp_path, ALICE_WRITER) == ([boundary_root], None)
    assert not old.exists()
    assert young.exists()
    assert blob_path(tmp_path, kept_data).read_bytes() == kept_data
    assert not blob_path(tmp_path, expired_data).exists()


def test_open_fd_pins_bytes_across_concurrent_trash_and_purge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """DELETE journaling makes a writer wait until a metadata reader pins the blob; unlink cannot break the FD."""
    payload = b"pinned"
    entry = files.create_file(tmp_path, ALICE_WRITER, name="download", content_bytes=payload)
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
        root = trash_latest(tmp_path, entry)
        trash.purge_trash(tmp_path, ALICE_WRITER, entry_id=root.entry_id, expected_etag=root.etag)

    monkeypatch.setattr(store, "open_blob", gated_open)
    monkeypatch.setattr(store, "timestamp_ms", signal_trash)
    with ThreadPoolExecutor(2) as executor:
        reader = executor.submit(files.open_file_blob, tmp_path, ROOM, entry.entry_id)
        try:
            assert reader_in_open.wait(timeout=5)
            writer = executor.submit(purge)
            assert writer_trash_started.wait(timeout=5)
            assert not writer.done()
            assert blob_path(tmp_path, payload).exists()
        finally:
            may_open.set()
        _, _, fd = reader.result(timeout=5)
        try:
            writer.result(timeout=5)
            assert not blob_path(tmp_path, payload).exists()
            assert os.read(fd, len(payload)) == payload
        finally:
            os.close(fd)
