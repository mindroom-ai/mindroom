"""Apply Codex-format patches from a shell, without loading the agent runtime."""

from __future__ import annotations

import errno
import io
import os
import re
import stat
import sys
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.atomic_file import atomic_write_file_at

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["main"]

_BEGIN = "*** Begin Patch"
_END = "*** End Patch"
_ENVIRONMENT = "*** Environment ID:"
_FILE_HEADER = re.compile(r"\*\*\* (Add|Delete|Update) File: (.+)")
_MOVE = "*** Move to: "
_EOF = "*** End of File"
_STATUS = {"Add": "A", "Update": "M", "Delete": "D"}
_PUNCTUATION = str.maketrans(
    {
        char: replacement
        for chars, replacement in (
            ("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
            ("\u2018\u2019\u201a\u201b", "'"),
            ("\u201c\u201d\u201e\u201f", '"'),
            ("\u00a0\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000", " "),
        )
        for char in chars
    },
)


class _ApplyPatchError(Exception):
    """The patch could not be parsed or applied."""


@dataclass
class _Chunk:
    anchor: str | None = None
    old: list[str] = field(default_factory=list)
    new: list[str] = field(default_factory=list)
    context: list[tuple[int, int]] = field(default_factory=list)
    eof: bool = False

    def append(self, line: str) -> None:
        prefix, text = (line or " ")[0], line[1:]
        if prefix == " ":
            self.context.append((len(self.old), len(self.new)))
        if prefix != "+":
            self.old.append(text)
        if prefix != "-":
            self.new.append(text)


@dataclass
class _Hunk:
    action: str
    path: str
    additions: list[str] = field(default_factory=list)
    chunks: list[_Chunk] = field(default_factory=list)
    destination: str | None = None


def _check_chunk(chunk: _Chunk, lineno: int) -> None:
    if not (chunk.old or chunk.new):
        msg = f"Invalid patch hunk on line {lineno}: Update hunk does not contain any lines"
        raise _ApplyPatchError(msg)


def _parse_update_line(hunk: _Hunk, line: str, lineno: int) -> None:
    marker = line.rstrip()
    chunk = hunk.chunks[-1] if hunk.chunks else None
    if marker.startswith(_MOVE) and chunk is None and hunk.destination is None:
        hunk.destination = marker.removeprefix(_MOVE)
        return
    if marker == "@@" or marker.startswith("@@ "):
        if chunk is not None:
            _check_chunk(chunk, lineno)
        hunk.chunks.append(_Chunk(anchor=marker[3:] or None))
        return
    if chunk is not None and chunk.eof:
        if marker:
            msg = f"Invalid patch hunk on line {lineno}: Expected @@ after {_EOF}, got {line!r}"
            raise _ApplyPatchError(msg)
        return
    if marker == _EOF:
        if chunk is not None:
            _check_chunk(chunk, lineno)
            chunk.eof = True
        return
    if not line or line[0] in " +-":
        if chunk is None:
            chunk = _Chunk()
            hunk.chunks.append(chunk)
        chunk.append(line)
        return
    msg = f"Invalid patch hunk on line {lineno}: Unexpected update line {line!r}"
    raise _ApplyPatchError(msg)


def _patch_body(patch: str) -> list[str]:
    # Split only LF/CRLF, not Unicode line separators that can occur in file contents.
    lines = [line.removesuffix("\r") for line in patch.strip().split("\n")]
    if len(lines) >= 4 and lines[0] in {"<<EOF", "<<'EOF'", '<<"EOF"'} and lines[-1].endswith("EOF"):
        lines = lines[1:-1]
    if lines[0].strip() != _BEGIN:
        msg = f"Invalid patch: The first line of the patch must be '{_BEGIN}'"
        raise _ApplyPatchError(msg)
    if lines[-1].strip() != _END:
        msg = f"Invalid patch: The last line of the patch must be '{_END}'"
        raise _ApplyPatchError(msg)

    return lines[1:-1]


def _parse_patch(patch: str) -> list[_Hunk]:
    hunks: list[_Hunk] = []
    hunk = None
    for lineno, line in enumerate(_patch_body(patch), 2):
        # In an update, a leading space makes even a header-looking line into context.
        marker = line.rstrip() if hunk is not None and hunk.action == "Update" else line.strip()
        if lineno == 2 and marker.startswith(_ENVIRONMENT):
            if not marker.removeprefix(_ENVIRONMENT).strip():
                msg = "Invalid patch: apply_patch environment_id cannot be empty"
                raise _ApplyPatchError(msg)
            continue
        if header := _FILE_HEADER.fullmatch(marker):
            hunk = _Hunk(header[1], header[2])
            hunks.append(hunk)
        elif hunk is not None and hunk.action == "Add" and line.startswith("+"):
            hunk.additions.append(line[1:] + "\n")
        elif hunk is not None and hunk.action == "Update":
            _parse_update_line(hunk, line, lineno)
        else:
            msg = f"Invalid patch hunk on line {lineno}: {line!r} is not a valid hunk header"
            raise _ApplyPatchError(msg)

    for hunk in hunks:
        if "\0" in hunk.path or (hunk.destination is not None and "\0" in hunk.destination):
            msg = "Invalid patch: File paths cannot contain a NUL byte"
            raise _ApplyPatchError(msg)
        if hunk.action == "Update" and (not hunk.chunks or not (hunk.chunks[-1].old or hunk.chunks[-1].new)):
            msg = f"Invalid patch hunk: Update file hunk for path {hunk.path!r} is empty"
            raise _ApplyPatchError(msg)
    return hunks


def _normalize(line: str) -> str:
    return line.strip().translate(_PUNCTUATION)


def _seek(lines: list[str], pattern: list[str], start: int, eof: bool = False) -> int | None:
    if not pattern:
        return start
    last = len(lines) - len(pattern)
    candidates = range(max(start, last) if eof else start, last + 1)
    for normalize in (str, str.rstrip, str.strip, _normalize):
        expected = [normalize(line) for line in pattern]
        for index in candidates:
            if all(normalize(lines[index + offset]) == line for offset, line in enumerate(expected)):
                return index
    return None


def _locate_chunk(lines: list[str], chunk: _Chunk, start: int, path: str) -> tuple[int, int, list[str]]:
    old, new = chunk.old, chunk.new
    index = _seek(lines, old, start, chunk.eof)
    if index is None and old[-1] == "":
        # The patch may spell the final newline as an extra empty line.
        old = old[:-1]
        if new and new[-1] == "":
            new = new[:-1]
        index = _seek(lines, old, start, chunk.eof)
    if index is None:
        msg = f"Failed to find expected lines in {path}:\n" + "\n".join(chunk.old)
        raise _ApplyPatchError(msg)
    return index, len(old), new


def _replacements(lines: list[str], chunks: list[_Chunk], path: str) -> list[tuple[int, int, list[str]]]:
    edits = []
    start = 0
    for chunk in chunks:
        if chunk.anchor is not None:
            anchor = _seek(lines, [chunk.anchor], start)
            if anchor is None:
                msg = f"Failed to find context {chunk.anchor!r} in {path}"
                raise _ApplyPatchError(msg)
            start = anchor + 1
        if not chunk.old:
            # Codex appends insertion-only chunks even when they have an anchor.
            edits.append((len(lines), len(lines), chunk.new))
            continue

        index, old_len, new = _locate_chunk(lines, chunk, start, path)

        # Replace only runs between context lines, preserving their original bytes.
        left = right = 0
        for old_context, new_context in chunk.context:
            if old_context >= old_len or new_context >= len(new):
                break  # The trailing blank line may have been dropped above.
            if (left, right) != (old_context, new_context):
                edits.append((index + left, index + old_context, new[right:new_context]))
            left, right = old_context + 1, new_context + 1
        if (left, right) != (old_len, len(new)):
            edits.append((index + left, index + old_len, new[right:]))
        start = index + old_len
    return sorted(edits, key=lambda edit: edit[0])


def _update(path: Path, hunk: _Hunk) -> str:
    with path.open(encoding="utf-8", newline="") as source:
        raw = source.readlines()
    lines = [line.rstrip("\r\n") for line in raw]
    ending = (raw[0][len(lines[0]) :] if raw else "") or "\n"
    if raw and raw[-1] == lines[-1]:
        raw[-1] += ending

    result: list[str] = []
    copied = 0
    for start, stop, replacement in _replacements(lines, hunk.chunks, hunk.path):
        result.extend(raw[copied:start])
        result.extend(line + ending for line in replacement)
        copied = stop
    result.extend(raw[copied:])
    return "".join(result)


def _regular_stat(path: Path) -> os.stat_result:
    info = path.stat()
    mode = info.st_mode
    if not stat.S_ISREG(mode):
        kind = "Is a directory" if stat.S_ISDIR(mode) else "Not a regular file"
        msg = f"{kind}: {path}"
        raise _ApplyPatchError(msg)
    return info


def _writable_stat(path: Path) -> os.stat_result:
    info = _regular_stat(path)
    if not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    return info


def _write_file(path: Path, payload: bytes, owner_stat: os.stat_result | None = None) -> None:
    if owner_stat is None:
        # A new Add uses the process umask; exclusive creation cannot truncate an existing file.
        try:
            new_file = path.open("xb")
        except FileExistsError:
            owner_stat = _writable_stat(path)
        else:
            with new_file:
                new_file.write(payload)
            return
    else:
        with suppress(FileNotFoundError):
            _writable_stat(path)

    mode = stat.S_IMODE(owner_stat.st_mode) & 0o777
    directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with atomic_write_file_at(directory_fd, path.name, file_mode=mode) as output:
            for uid in (owner_stat.st_uid, -1):
                with suppress(OSError):
                    os.fchown(output.fileno(), uid, owner_stat.st_gid)
                    break
            output.write(payload)
    finally:
        os.close(directory_fd)


def _target(path: Path) -> Path:
    # Replace the referent, not the symlink that an ordinary write would follow.
    return path.resolve() if path.is_symlink() else path


def _same_file(path: Path, destination: Path) -> bool:
    try:
        return path.samefile(destination)
    except FileNotFoundError:
        return False


def _apply_update(path: Path, hunk: _Hunk) -> None:
    source = _target(path)
    owner_stat = _regular_stat(source)
    payload = _update(source, hunk).encode("utf-8")
    if hunk.destination is None:
        _write_file(source, payload, owner_stat)
        return

    destination = Path(hunk.destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    same_file = _same_file(path, destination)
    if (
        same_file
        and path.name != destination.name
        and path.name.casefold() == destination.name.casefold()
        and _same_file(path.parent, destination.parent)
        and os.path.samestat(path.lstat(), destination.lstat())
    ):
        # On case-insensitive filesystems, write the entry once, then change its spelling.
        _write_file(source, payload, owner_stat)
        path.rename(destination)
        return

    target = _target(destination)
    _write_file(target, payload, owner_stat)
    if not _same_file(path, destination) and not _same_file(path, target):
        path.unlink()


def _apply_patch(patch: str) -> list[str]:
    """Apply a patch relative to the current directory and return its summary lines."""
    hunks = _parse_patch(patch)
    if not hunks:
        msg = "No files were modified."
        raise _ApplyPatchError(msg)

    affected: dict[str, list[str]] = {status: [] for status in _STATUS.values()}
    try:
        for hunk in hunks:
            path = Path(hunk.path)
            if hunk.action == "Delete":
                if path.is_dir():
                    msg = f"Cannot delete {hunk.path!r}: path is a directory"
                    raise _ApplyPatchError(msg)
                path.unlink()
            elif hunk.action == "Add":
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_file(_target(path), "".join(hunk.additions).encode("utf-8"))
            else:
                _apply_update(path, hunk)
            affected[_STATUS[hunk.action]].append(hunk.destination or hunk.path)
    except (OSError, UnicodeError) as error:
        raise _ApplyPatchError(str(error)) from error
    return [f"{status} {path}" for status, paths in affected.items() for path in paths]


def main(argv: Sequence[str] | None = None) -> int:
    """Apply the single patch argument, or read a patch from stdin."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) > 1:
        print("Error: apply_patch accepts exactly one argument.", file=sys.stderr)
        return 2

    try:
        if args:
            patch = os.fsencode(args[0]).decode("utf-8")
        else:
            patch = (
                sys.stdin.buffer.read().decode("utf-8") if isinstance(sys.stdin, io.TextIOWrapper) else sys.stdin.read()
            )
            if not patch:
                print("Usage: apply_patch 'PATCH'\n       echo 'PATCH' | apply_patch", file=sys.stderr)
                return 2
        summary = _apply_patch(patch)
    except (_ApplyPatchError, OSError, UnicodeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print("Success. Updated the following files:", *summary, sep="\n")
    return 0
