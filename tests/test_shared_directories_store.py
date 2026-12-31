"""Tests for the shared directory ledger and its storage."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import replace
from pathlib import Path  # noqa: TC003

import pytest

from mindroom.shared_directories.store import (
    PendingInvitation,
    SharedDirectory,
    SharedDirectoryError,
    accept_shared_directory_invitation,
    add_shared_directory_member,
    create_shared_directory,
    decline_shared_directory_invitation,
    delete_shared_directory,
    invite_pending_shared_directory_member,
    load_shared_directories,
    remove_shared_directory_member,
)
from tests.runtime_fixture_helpers import test_runtime_paths

_INVITATION = PendingInvitation(agent="bob", requester="@a:localhost", requested_at="2026-11-12T10:00:00+00:00")


def test_create_writes_ledger_and_real_directory(tmp_path: Path) -> None:
    """Creating a directory records it and makes a real directory below the storage root."""
    runtime_paths = test_runtime_paths(tmp_path)

    created = create_shared_directory(runtime_paths, owner="alice", name="report")

    assert created == SharedDirectory(owner="alice", name="report", members=())
    assert (runtime_paths.storage_root / "shared_directories" / "alice" / "report").is_dir()
    assert load_shared_directories(runtime_paths) == (created,)


def test_create_refuses_duplicate(tmp_path: Path) -> None:
    """An owner cannot create two directories with the same name."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")

    with pytest.raises(SharedDirectoryError, match="alice already has a shared directory named 'report'"):
        create_shared_directory(runtime_paths, owner="alice", name="report")


@pytest.mark.parametrize("name", ["..", "a/b", "Report", "-x", "x" * 65, ""])
def test_invalid_names_are_refused(tmp_path: Path, name: str) -> None:
    """Names that could escape or collide are refused before touching the filesystem."""
    runtime_paths = test_runtime_paths(tmp_path)

    with pytest.raises(SharedDirectoryError, match="Shared directory names"):
        create_shared_directory(runtime_paths, owner="alice", name=name)

    assert not (runtime_paths.storage_root / "shared_directories").exists()
    assert load_shared_directories(runtime_paths) == ()


def test_create_refuses_owner_directory_replaced_by_link(tmp_path: Path) -> None:
    """A linked owner directory is refused, so nothing is created through the link."""
    runtime_paths = test_runtime_paths(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (runtime_paths.storage_root / "shared_directories").mkdir(parents=True)
    (runtime_paths.storage_root / "shared_directories" / "alice").symlink_to(outside)

    with pytest.raises(SharedDirectoryError, match="could not be created"):
        create_shared_directory(runtime_paths, owner="alice", name="report")

    assert list(outside.iterdir()) == []
    assert load_shared_directories(runtime_paths) == ()


def test_members_add_and_remove(tmp_path: Path) -> None:
    """Adding and removing members is idempotent and keeps members sorted."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")

    added, changed = add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    assert (added.members, changed) == (("bob",), True)
    assert add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")[1] is False
    added, _ = add_shared_directory_member(runtime_paths, owner="alice", name="report", member="ann")
    assert added.members == ("ann", "bob")
    assert load_shared_directories(runtime_paths)[0].members == ("ann", "bob")

    before, after = remove_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    assert (before.members, after.members) == (("ann", "bob"), ("ann",))
    before, after = remove_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    assert before == after
    assert load_shared_directories(runtime_paths)[0].members == ("ann",)


def test_delete_empties_the_directory_without_following_links(tmp_path: Path) -> None:
    """Deleting removes the record and every file, never what a planted link points at."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"
    (share / "notes").mkdir()
    (share / "notes" / "summary.md").write_text("hello", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep", encoding="utf-8")
    (share / "escape").symlink_to(outside)

    removed = delete_shared_directory(runtime_paths, owner="alice", name="report")

    assert removed == SharedDirectory(owner="alice", name="report", members=("bob",))
    assert list(share.iterdir()) == []
    assert (outside / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert load_shared_directories(runtime_paths) == ()


def test_delete_succeeds_when_the_tree_is_already_gone(tmp_path: Path) -> None:
    """Deleting a directory whose tree is already gone still forgets it."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    (runtime_paths.storage_root / "shared_directories" / "alice" / "report").rmdir()

    delete_shared_directory(runtime_paths, owner="alice", name="report")

    assert load_shared_directories(runtime_paths) == ()


@pytest.mark.parametrize(
    "operation",
    [
        lambda runtime_paths: add_shared_directory_member(runtime_paths, owner="alice", name="nope", member="bob"),
        lambda runtime_paths: remove_shared_directory_member(runtime_paths, owner="alice", name="nope", member="bob"),
        lambda runtime_paths: delete_shared_directory(runtime_paths, owner="alice", name="nope"),
        lambda runtime_paths: invite_pending_shared_directory_member(
            runtime_paths,
            owner="alice",
            name="nope",
            invitation=_INVITATION,
        ),
        lambda runtime_paths: accept_shared_directory_invitation(
            runtime_paths,
            owner="alice",
            name="nope",
            agent_name="bob",
        ),
    ],
)
def test_unknown_directory_is_refused(tmp_path: Path, operation: object) -> None:
    """Mutating a directory the owner does not have is refused."""
    runtime_paths = test_runtime_paths(tmp_path)

    with pytest.raises(SharedDirectoryError, match="alice has no shared directory named 'nope'"):
        operation(runtime_paths)  # type: ignore[operator]


def test_unreadable_ledger_lists_nothing_and_refuses_changes(tmp_path: Path) -> None:
    """An unparseable ledger lists no directories, and no change writes over its records."""
    runtime_paths = test_runtime_paths(tmp_path)
    ledger = runtime_paths.storage_root / "tracking" / "shared_directories.json"
    ledger.parent.mkdir(parents=True)
    broken = '{"alice/report": {"owner": "alice"}, "broken": 3'
    ledger.write_text(broken, encoding="utf-8")

    assert load_shared_directories(runtime_paths) == ()
    with pytest.raises(SharedDirectoryError, match="nothing was changed"):
        create_shared_directory(runtime_paths, owner="alice", name="notes")
    assert ledger.read_text(encoding="utf-8") == broken


def test_recreating_a_deleted_directory_reuses_it(tmp_path: Path) -> None:
    """Workers that still mount a deleted directory reach the files of the one created again under its name."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"
    mounted = share.stat()
    delete_shared_directory(runtime_paths, owner="alice", name="report")

    create_shared_directory(runtime_paths, owner="alice", name="report")

    assert share.stat().st_ino == mounted.st_ino


def test_malformed_records_are_dropped(tmp_path: Path) -> None:
    """Records with an invalid shape or name are ignored."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    ledger = runtime_paths.storage_root / "tracking" / "shared_directories.json"
    ledger.write_text(
        ledger.read_text(encoding="utf-8").replace(
            "{",
            '{"bob/x": {"owner": "bob", "name": "../x", "members": []}, ',
            1,
        ),
        encoding="utf-8",
    )

    assert [directory.name for directory in load_shared_directories(runtime_paths)] == ["report"]


def test_concurrent_invites_keep_every_member(tmp_path: Path) -> None:
    """Concurrent invitations never lose a member."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    members = [f"m{index}" for index in range(16)]
    threads = [
        threading.Thread(
            target=add_shared_directory_member,
            args=(runtime_paths,),
            kwargs={"owner": "alice", "name": "report", "member": member},
        )
        for member in members
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert load_shared_directories(runtime_paths)[0].members == tuple(sorted(members))


def test_delete_keeps_the_record_when_the_owner_directory_is_a_link(tmp_path: Path) -> None:
    """A linked owner directory is never followed, and the record stays so the delete can be retried."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    owner_directory = runtime_paths.storage_root / "shared_directories" / "alice"
    moved = tmp_path / "moved"
    owner_directory.rename(moved)
    owner_directory.symlink_to(moved)

    with pytest.raises(SharedDirectoryError, match="could not be deleted"):
        delete_shared_directory(runtime_paths, owner="alice", name="report")

    assert (moved / "report").is_dir()
    assert [directory.name for directory in load_shared_directories(runtime_paths)] == ["report"]


def test_pending_invitations_stay_out_of_what_older_readers_read(tmp_path: Path) -> None:
    """A pending invitation lives beside the record's members, which is all an older reader reads, so it grants nothing.

    An older reader parses ``owner``, ``name``, and a list of string ``members``, and ignores other fields.
    """
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="ann")

    invite_pending_shared_directory_member(runtime_paths, owner="alice", name="report", invitation=_INVITATION)

    ledger = runtime_paths.storage_root / "tracking" / "shared_directories.json"
    assert json.loads(ledger.read_text(encoding="utf-8")) == {
        "alice/report": {
            "owner": "alice",
            "name": "report",
            "members": ["ann"],
            "writers": [],
            "pending": [
                {
                    "agent": "bob",
                    "requester": "@a:localhost",
                    "requested_at": "2026-11-12T10:00:00+00:00",
                    "access": "read",
                },
            ],
        },
    }
    assert load_shared_directories(runtime_paths)[0].pending == (_INVITATION,)


def test_a_record_without_pending_invitations_reads_as_having_none(tmp_path: Path) -> None:
    """Records an older image wrote have no pending field and read as directories nobody is waiting to join."""
    runtime_paths = test_runtime_paths(tmp_path)
    ledger = runtime_paths.storage_root / "tracking" / "shared_directories.json"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(
        json.dumps({"alice/report": {"owner": "alice", "name": "report", "members": ["bob"]}}),
        encoding="utf-8",
    )

    assert load_shared_directories(runtime_paths) == (SharedDirectory(owner="alice", name="report", members=("bob",)),)


def test_writers_stay_out_of_what_older_readers_read(tmp_path: Path) -> None:
    """Write access lives beside the record's members, so an older reader lets every member only read."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="ann")
    add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob", access="write")

    record = json.loads((runtime_paths.storage_root / "tracking" / "shared_directories.json").read_text())

    assert record["alice/report"]["members"] == ["ann", "bob"]
    assert record["alice/report"]["writers"] == ["bob"]


@pytest.mark.parametrize("writers", [None, "bob", {"bob": True}, [["bob"], 3], ["carl"]])
def test_malformed_or_unknown_writers_only_read(tmp_path: Path, writers: object) -> None:
    """A writers field that does not list a member grants nothing beyond reading."""
    runtime_paths = test_runtime_paths(tmp_path)
    ledger = runtime_paths.storage_root / "tracking" / "shared_directories.json"
    ledger.parent.mkdir(parents=True)
    record = {"owner": "alice", "name": "report", "members": ["bob"], "writers": writers}
    ledger.write_text(json.dumps({"alice/report": record}), encoding="utf-8")

    [directory] = load_shared_directories(runtime_paths)

    assert (directory.member_access("bob"), directory.member_access("carl")) == ("read", None)


def test_member_access_changes_only_when_named(tmp_path: Path) -> None:
    """A member starts read-only, keeps its access when none is named, and loses write access with its membership."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    results = [
        add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob", access=access)
        for access in (None, "write", None, "read", "write")
    ]

    assert [(directory.member_access("bob"), changed) for directory, changed in results] == [
        ("read", True),
        ("write", True),
        ("write", False),
        ("read", True),
        ("write", True),
    ]
    remove_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    readded, _ = add_shared_directory_member(runtime_paths, owner="alice", name="report", member="bob")
    assert readded.member_access("bob") == "read"


def test_delete_continues_when_another_writer_removes_an_entry_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry another agent's worker removes during a delete does not leave the remaining files behind."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"
    for name in ("a.md", "b.md", "c.md"):
        (share / name).write_text("x", encoding="utf-8")
    real_unlink = os.unlink

    def unlink_after_another_writer(path: str, *, dir_fd: int | None = None) -> None:
        real_unlink(path, dir_fd=dir_fd)
        raise FileNotFoundError(path)

    monkeypatch.setattr("mindroom.shared_directories.store.os.unlink", unlink_after_another_writer)
    delete_shared_directory(runtime_paths, owner="alice", name="report")

    assert list(share.iterdir()) == []
    assert load_shared_directories(runtime_paths) == ()


def test_delete_keeps_the_record_when_another_writer_adds_a_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file another agent's worker adds during a delete keeps the record, so the delete can be retried."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"
    (share / "a.md").write_text("x", encoding="utf-8")
    real_unlink = os.unlink

    def unlink_beside_another_writer(path: str, *, dir_fd: int | None = None) -> None:
        real_unlink(path, dir_fd=dir_fd)
        (share / "late.md").write_text("x", encoding="utf-8")

    with monkeypatch.context() as patch:
        patch.setattr("mindroom.shared_directories.store.os.unlink", unlink_beside_another_writer)
        with pytest.raises(SharedDirectoryError, match="could not be deleted: Directory not empty"):
            delete_shared_directory(runtime_paths, owner="alice", name="report")

    assert [directory.name for directory in load_shared_directories(runtime_paths)] == ["report"]
    delete_shared_directory(runtime_paths, owner="alice", name="report")
    assert list(share.iterdir()) == []


@pytest.mark.parametrize("swapped", [False, True])
def test_delete_keeps_the_record_when_another_writer_changes_a_subdirectory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    swapped: bool,
) -> None:
    """A subdirectory removed once opened, or swapped for a link before that, fails the delete without following it."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    share = runtime_paths.storage_root / "shared_directories" / "alice" / "report"
    (share / "sub").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.md").write_text("x", encoding="utf-8")
    real_open = os.open

    def open_beside_another_writer(path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None) -> int:
        if path != "sub":
            return real_open(path, flags, mode, dir_fd=dir_fd)
        if swapped:
            (share / "sub").rmdir()
            (share / "sub").symlink_to(outside)
            return real_open(path, flags, mode, dir_fd=dir_fd)
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        (share / "sub").rmdir()
        return descriptor

    with monkeypatch.context() as patch:
        patch.setattr("mindroom.workers.worker_retirement.os.open", open_beside_another_writer)
        with pytest.raises(SharedDirectoryError, match="its files changed meanwhile; try again"):
            delete_shared_directory(runtime_paths, owner="alice", name="report")

    assert [directory.name for directory in load_shared_directories(runtime_paths)] == ["report"]
    delete_shared_directory(runtime_paths, owner="alice", name="report")
    assert list(share.iterdir()) == []
    assert (outside / "keep.md").exists()


def test_pending_access_changes_only_when_named_and_applies_on_accept(tmp_path: Path) -> None:
    """Inviting again replaces a waiting invitation only for another access, and accepting gives what it offers."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    write = replace(_INVITATION, access="write")

    def invite(invitation: PendingInvitation, *, keep_access: bool = False) -> tuple[PendingInvitation, ...]:
        return invite_pending_shared_directory_member(
            runtime_paths,
            owner="alice",
            name="report",
            invitation=invitation,
            keep_access=keep_access,
        )[1].pending

    assert invite(_INVITATION) == (_INVITATION,)
    assert invite(write) == (write,)
    assert invite(_INVITATION, keep_access=True) == (write,)
    assert load_shared_directories(runtime_paths)[0].pending == (write,)

    accepted = accept_shared_directory_invitation(runtime_paths, owner="alice", name="report", agent_name="bob")

    assert (accepted.members, accepted.writers, accepted.pending) == (("bob",), ("bob",), ())


def test_accept_and_decline_need_a_pending_invitation(tmp_path: Path) -> None:
    """Accepting moves the invited agent into members once; declining drops the invitation once."""
    runtime_paths = test_runtime_paths(tmp_path)
    create_shared_directory(runtime_paths, owner="alice", name="report")
    invite_pending_shared_directory_member(runtime_paths, owner="alice", name="report", invitation=_INVITATION)

    accepted = accept_shared_directory_invitation(runtime_paths, owner="alice", name="report", agent_name="bob")

    assert (accepted.members, accepted.pending) == (("bob",), ())
    for answer in (accept_shared_directory_invitation, decline_shared_directory_invitation):
        with pytest.raises(SharedDirectoryError, match="bob has no pending invitation"):
            answer(runtime_paths, owner="alice", name="report", agent_name="bob")
    carl = PendingInvitation(agent="carl", requester="@a:localhost", requested_at="2026-11-12T10:00:00+00:00")
    invite_pending_shared_directory_member(runtime_paths, owner="alice", name="report", invitation=carl)

    declined = decline_shared_directory_invitation(runtime_paths, owner="alice", name="report", agent_name="carl")

    assert (declined.members, declined.pending) == (("bob",), ())
