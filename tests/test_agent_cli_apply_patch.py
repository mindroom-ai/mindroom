"""Codex-format patch application through the standalone CLI seam."""

from __future__ import annotations

import io
import sys
from typing import TYPE_CHECKING

import pytest

from mindroom.agent_cli.apply_patch import ApplyPatchError, apply_patch, main

if TYPE_CHECKING:
    from pathlib import Path


def _patch(hunks: str) -> str:
    return f"*** Begin Patch\n{hunks}\n*** End Patch\n"


def test_argv_applies_all_file_operations_and_groups_the_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Apply in patch order, but print additions, modifications and deletions in that order."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "old.txt").write_text("obsolete\n")
    (tmp_path / "edit.txt").write_text("before\n")
    patch = (
        "\n   *** Begin Patch  \n"
        "*** Delete File: ./old.txt\n"
        "*** Add File: ./nested//deeper/new.txt \n"
        "+first\n"
        "+\n"
        "+  nonbreaking\u2028content  \n"
        "*** Update File: ./edit.txt\n"
        "-before\n"
        "+after\n"
        "  *** End Patch  \n"
    ).replace("\n", "\r\n")
    monkeypatch.setattr(sys, "argv", ["apply_patch", patch])

    assert main() == 0
    assert capsys.readouterr() == (
        "Success. Updated the following files:\nA ./nested//deeper/new.txt\nM ./edit.txt\nD ./old.txt\n",
        "",
    )
    assert not (tmp_path / "old.txt").exists()
    assert (tmp_path / "nested/deeper/new.txt").read_bytes() == "first\n\n  nonbreaking\u2028content  \n".encode()
    assert (tmp_path / "edit.txt").read_bytes() == b"after\n"


def test_ordered_chunks_use_anchors_and_match_the_end_of_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unprefixed blank lines and indented patch markers are context, not delimiters."""
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("preamble\n\n*** Add File: literal\nmarker\nchange\nmarker 2\nchange\nrepeat\nrepeat\n")
    patch = _patch(
        "*** Update File: file.txt\n"
        " preamble\n"
        "\n"
        " *** Add File: literal\n"
        "@@ marker 2\n"
        "-change\n"
        "+selected\n"
        "@@\n"
        "-repeat\n"
        "+tail\n"
        "*** End of File\n",
    )

    assert apply_patch(patch) == ["M file.txt"]
    assert file.read_bytes() == b"preamble\n\n*** Add File: literal\nmarker\nchange\nmarker 2\nselected\nrepeat\ntail\n"


def test_update_retries_a_trailing_empty_context_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A final newline is not an extra source line, even at EOF."""
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_bytes(b"header\ntail\n")
    patch = _patch("*** Update File: file.txt\n@@\n-tail\n+changed\n \n*** End of File")

    assert apply_patch(patch) == ["M file.txt"]
    assert file.read_bytes() == b"header\nchanged\n"


def test_insertion_only_chunk_appends_even_with_an_anchor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An anchor alone does not turn an append into insertion before later source lines."""
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text("heading\nbody\n")
    patch = _patch("*** Update File: file.txt\n@@ heading\n+appended\n@@\n body\n+last")

    assert apply_patch(patch) == ["M file.txt"]
    assert file.read_bytes() == b"heading\nbody\nappended\nlast\n"


@pytest.mark.parametrize("destination", ["new.txt", "nested/deeper/new.txt", "alias/../old.txt"])
def test_update_and_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, destination: str) -> None:
    """Report the destination spelling and do not unlink the file when both paths resolve to it."""
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "old.txt"
    source.write_bytes(b"before\n")
    (tmp_path / "alias").mkdir()
    patch = _patch(f"*** Update File: old.txt\n*** Move to: {destination}\n@@\n-before\n+after")

    assert apply_patch(patch) == [f"M {destination}"]
    target = tmp_path / destination
    assert target.read_bytes() == b"after\n"
    assert source.exists() == (source == target.resolve())


@pytest.mark.parametrize(
    ("source", "pattern", "expected"),
    [
        ("needle  \nneedle\n", "needle", "needle  \nmatched\n"),
        (" needle\nneedle\t\n", "needle", " needle\nmatched\n"),
        ("  a—b\na-b\n", " a-b", "  a—b\nmatched\n"),
        (
            "  \u2018left\u2019\u2212\u201cright\u201d\u00a0a\u2013b\u2009c\u3000d\n",
            "'left'-\"right\" a-b c d",
            "matched\n",
        ),
    ],
    ids=["exact-first", "rstrip-before-strip", "strip-before-unicode", "unicode-fallback"],
)
def test_matching_uses_the_strongest_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    pattern: str,
    expected: str,
) -> None:
    """An earlier fuzzy match must not beat a later exact or less fuzzy match."""
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_text(source, encoding="utf-8")

    assert apply_patch(_patch(f"*** Update File: file.txt\n@@\n-{pattern}\n+matched")) == ["M file.txt"]
    assert file.read_text(encoding="utf-8") == expected


@pytest.mark.parametrize(
    ("before", "expected"),
    [(b"keep \r\nold\rlast", b"keep \r\nnew\r\nlast\r\n"), (b"keep \nold\r\nlast\r", b"keep \nnew\nlast\r")],
)
def test_updates_preserve_context_and_choose_the_first_line_ending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    before: bytes,
    expected: bytes,
) -> None:
    """Preserve fuzzy-matched lines and terminate an unterminated final line in the preferred style."""
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "file.txt"
    file.write_bytes(before)

    assert apply_patch(_patch("*** Update File: file.txt\n@@\n keep\n-old\n+new\n last")) == ["M file.txt"]
    assert file.read_bytes() == expected


@pytest.mark.parametrize("opener", ["<<EOF", "<<'EOF'", '<<"EOF"'])
def test_cli_unwraps_literal_heredocs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: str) -> None:
    """Tolerate a shell heredoc that was passed literally as one argument."""
    monkeypatch.chdir(tmp_path)
    patch = _patch("*** Add File: file.txt\n+value")
    assert main([f"{opener}\n{patch}EOF\n"]) == 0
    assert (tmp_path / "file.txt").read_text() == "value\n"


def test_cli_reads_from_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A patch piped through stdin needs no arguments."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(_patch("*** Add File: file.txt\n+hello")))

    assert main([]) == 0
    assert capsys.readouterr() == ("Success. Updated the following files:\nA file.txt\n", "")
    assert (tmp_path / "file.txt").read_bytes() == b"hello\n"


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], "Usage: apply_patch 'PATCH'\n       echo 'PATCH' | apply_patch\n"),
        (["one", "two"], "Error: apply_patch accepts exactly one argument.\n"),
    ],
)
def test_cli_usage_errors(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected: str,
) -> None:
    """Usage errors go to stderr and have a distinct status from invalid patches."""
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    assert main(argv) == 2
    assert capsys.readouterr() == ("", expected)


@pytest.mark.parametrize("argv", [[], ["\udcff"]], ids=["stdin", "argv"])
def test_cli_rejects_invalid_utf8_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """Read bytes as UTF-8 regardless of the shell's default text encoding."""
    with io.TextIOWrapper(io.BytesIO(b"\xff"), encoding="latin-1") as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        assert main(argv) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "utf-8" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("hunks", "message"),
    [
        ("*** Delete File: missing.txt", "No such file"),
        ("*** Delete File: folder", "is a directory"),
        ("*** Add File: folder\n+new", "Is a directory"),
        ("*** Update File: missing.txt\n+new", "No such file"),
        ("*** Update File: folder\n+new", "Is a directory"),
        ("*** Update File: file.txt\n@@ missing\n+new", "Failed to find context"),
        ("*** Update File: file.txt\n-first\n+new\n*** End of File", "Failed to find expected lines"),
        ("*** Update File: file.txt\n*** Move to: folder", "is empty"),
        ("*** Update File: invalid-utf8.txt\n+new", "can't decode"),
    ],
)
def test_patch_errors_are_clean_and_leave_the_target_intact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hunks: str,
    message: str,
) -> None:
    """Reject invalid operations without a traceback, directory deletion, or partial file update."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "folder").mkdir()
    (tmp_path / "file.txt").write_bytes(b"first\nlast\n")
    (tmp_path / "invalid-utf8.txt").write_bytes(b"\xff")

    assert main([_patch(hunks)]) == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert message in captured.err
    assert "Traceback" not in captured.err
    assert (tmp_path / "folder").is_dir()
    assert (tmp_path / "file.txt").read_bytes() == b"first\nlast\n"
    assert (tmp_path / "invalid-utf8.txt").read_bytes() == b"\xff"


def test_bad_patches_are_rejected_before_writes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parse the complete patch before any hunk can mutate the workspace."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ApplyPatchError, match=r"No files were modified\."):
        apply_patch("*** Begin Patch\n*** End Patch\n")
    with pytest.raises(ApplyPatchError, match="Invalid patch hunk"):
        apply_patch(_patch("*** Add File: added.txt\n+hello\n*** Update File: file.txt\n@@"))
    assert not (tmp_path / "added.txt").exists()
