"""Real filesystem checks for the locally authorized desktop file provider."""

import os
from pathlib import Path

import pytest

from mindroom.desktop.filesystem import DesktopFilesystem, DesktopFilesystemError


def test_lists_pinned_root_and_reads_bounded_utf8(tmp_path: Path) -> None:
    """A split codepoint resumes at its byte offset without data loss."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "nested").mkdir()
    (root / "nested" / "text.txt").write_text("a" * 16383 + "é" + "tail")
    files = DesktopFilesystem((root,))
    try:
        folders = files.list_folders()["folders"]
        assert len(folders) == 1
        root_id = folders[0]["id"]
        assert folders[0]["path"] == str(root)
        assert {entry["name"] for entry in files.list_directory(root_id)["entries"]} == {"nested"}
        assert files.list_directory(root_id, "nested")["entries"] == [{"name": "text.txt", "type": "file"}]
        first = files.read_file(root_id, "nested/text.txt")
        assert first["text"] == "a" * 16383
        assert first["offset"] == 0
        assert first["next_offset"] == 16383
        assert first["truncated"] is True
        second = files.read_file(root_id, "nested/text.txt", first["next_offset"])
        assert second["text"] == "étail"
        assert second["eof"] is True
    finally:
        files.close()


def test_rejects_traversal_links_binary_and_fifo(tmp_path: Path) -> None:
    """Unsafe paths and non-text files cannot escape or block a read."""
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (root / "linked").symlink_to(outside)
    (root / "parent").symlink_to(tmp_path, target_is_directory=True)
    (root / "binary").write_bytes(b"a\x00b")
    (root / "controls").write_bytes(b"a\x01b")
    os.mkfifo(root / "pipe")
    files = DesktopFilesystem((root,))
    try:
        root_id = files.list_folders()["folders"][0]["id"]
        for path in ("../outside.txt", str(outside), "linked", "parent/outside.txt", "pipe", "binary", "controls"):
            with pytest.raises(DesktopFilesystemError):
                files.read_file(root_id, path)
        with pytest.raises(DesktopFilesystemError):
            files.list_directory(root_id, "parent")
    finally:
        files.close()


def test_limits_directory_entries_and_closes_descriptors(tmp_path: Path) -> None:
    """Listings have a finite size and close disables later access."""
    root = tmp_path / "root"
    root.mkdir()
    for number in range(201):
        (root / f"{number:03}").write_text("x")
    files = DesktopFilesystem((root,))
    root_id = files.list_folders()["folders"][0]["id"]
    reply = files.list_directory(root_id)
    assert len(reply["entries"]) == 200
    assert reply["truncated"] is True
    files.close()
    with pytest.raises(DesktopFilesystemError):
        files.list_directory(root_id)


def test_oversized_offset_is_rejected_as_provider_error(tmp_path: Path) -> None:
    """An integer beyond OS offset range yields a controlled provider error."""
    (tmp_path / "file").write_text("text")
    files = DesktopFilesystem((tmp_path,))
    try:
        root_id = files.list_folders()["folders"][0]["id"]
        with pytest.raises(DesktopFilesystemError):
            files.read_file(root_id, "file", 2**128)
    finally:
        files.close()


def test_vanished_entry_is_skipped_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An entry that disappears between the scan and its stat is skipped, not fatal to the listing."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "gone").write_text("x")
    (root / "kept").write_text("x")
    original_stat = os.DirEntry.stat

    def flaky_stat(entry: os.DirEntry[str], *, follow_symlinks: bool = True) -> os.stat_result:
        if entry.name == "gone":
            message = "vanished between scan and stat"
            raise FileNotFoundError(message)
        return original_stat(entry, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os.DirEntry, "stat", flaky_stat)
    files = DesktopFilesystem((root,))
    try:
        root_id = files.list_folders()["folders"][0]["id"]
        assert files.list_directory(root_id)["entries"] == [{"name": "kept", "type": "file"}]
    finally:
        files.close()


def test_unknown_home_directory_still_closes_earlier_descriptors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose home directory cannot be determined closes descriptors already opened."""
    good = tmp_path / "good"
    good.mkdir()
    homeless = tmp_path / "homeless"
    homeless.mkdir()
    original_expanduser = Path.expanduser
    original_close = os.close
    closed_descriptors: list[int] = []

    def close_and_record(descriptor: int) -> None:
        closed_descriptors.append(descriptor)
        original_close(descriptor)

    def flaky_expanduser(path: Path) -> Path:
        if path == homeless:
            message = "Could not determine home directory."
            raise RuntimeError(message)
        return original_expanduser(path)

    monkeypatch.setattr(Path, "expanduser", flaky_expanduser)
    monkeypatch.setattr(os, "close", close_and_record)
    with pytest.raises(DesktopFilesystemError) as exc_info:
        DesktopFilesystem((good, homeless))
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert len(closed_descriptors) == 1


def test_resolve_upload_source_accepts_symlinked_ancestor_prefix_and_blocks_internal_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Symlinked OS prefixes outside an allowed root resolve cleanly while internal links stay blocked."""
    private_var = tmp_path / "private" / "var"
    real_root = private_var / "allowed"
    (real_root / "sub").mkdir(parents=True)
    sample = real_root / "sub" / "sample.txt"
    sample.write_bytes(b"hello upload")

    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (real_root / "escape_file.txt").symlink_to(outside)
    (real_root / "escape_dir").symlink_to(tmp_path, target_is_directory=True)
    (real_root / "loop_root").symlink_to(real_root, target_is_directory=True)

    alias_var = tmp_path / "var"
    alias_var.symlink_to(private_var, target_is_directory=True)
    sub_alias = tmp_path / "sub_alias"
    sub_alias.symlink_to(real_root / "sub", target_is_directory=True)
    monkeypatch.setenv("HOME", str(alias_var))

    files = DesktopFilesystem((alias_var / "allowed",))
    try:
        for upload_path in (
            str(alias_var / "allowed" / "sub" / "sample.txt"),
            str(real_root / "sub" / "sample.txt"),
            "~/allowed/sub/sample.txt",
        ):
            source = files.resolve_upload_source(upload_path)
            assert source.name == "sample.txt"
            assert source.display_path == str(sample)
            with source.open() as handle:
                assert handle.read() == b"hello upload"

        for rejected in (
            str(alias_var / "allowed" / "escape_file.txt"),
            str(alias_var / "allowed" / "escape_dir" / "outside.txt"),
            str(alias_var / "allowed" / "loop_root" / "sub" / "sample.txt"),
            str(real_root / "loop_root" / "sub" / "sample.txt"),
            f"{alias_var}/allowed/../outside.txt",
            f"{alias_var}/allowed/sub/../sub/sample.txt",
            str(alias_var / "allowed"),
            str(sub_alias / "sample.txt"),
            "sub/sample.txt",
        ):
            with pytest.raises(DesktopFilesystemError):
                files.resolve_upload_source(rejected)
    finally:
        files.close()
