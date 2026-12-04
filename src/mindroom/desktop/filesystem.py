"""Bounded, descriptor-confined reads from explicitly selected local folders."""

from __future__ import annotations

import hashlib
import heapq
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.path_confinement import (
    open_directory_within_root,
    open_regular_file_at,
    open_regular_file_within_root,
)

if TYPE_CHECKING:
    from typing import BinaryIO

__all__ = ["DesktopFilesystem", "DesktopFilesystemError"]

_MAX_ENTRIES = 200
_MAX_READ_BYTES = 16_384


class DesktopFilesystemError(ValueError):
    """Invalid or unavailable local file access."""


@dataclass(frozen=True, slots=True)
class _DesktopUploadSource:
    """One descriptor-confined local regular file authorized for desktop browser upload."""

    root_fd: int
    relative: Path
    display_path: str

    @property
    def name(self) -> str:
        """File basename presented to the browser upload input."""
        return self.relative.name

    def open(self) -> BinaryIO:
        """Open the regular file below its pinned folder descriptor without following symlinks."""
        parts = self.relative.parts
        with open_directory_within_root(self.root_fd, Path(*parts[:-1])) as directory:
            descriptor = open_regular_file_at(directory, parts[-1])
        try:
            return os.fdopen(descriptor, "rb")
        except BaseException:
            os.close(descriptor)
            raise


class DesktopFilesystem:
    """Read only below pinned, caller-authorized folder descriptors."""

    def __init__(self, roots: tuple[Path, ...]) -> None:
        self._roots: dict[str, tuple[Path, int]] = {}
        self._closed = False
        try:
            for root in roots:
                canonical = root.expanduser().resolve(strict=True)
                root_id = hashlib.sha256(os.fsencode(canonical)).hexdigest()
                if root_id in self._roots:
                    continue
                descriptor = os.open(canonical, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                self._roots[root_id] = (canonical, descriptor)
        except (OSError, ValueError, RuntimeError) as exc:
            # expanduser() raises RuntimeError when the home directory cannot be determined;
            # every failure must still close every descriptor opened so far.
            self.close()
            message = f"Cannot open local folder: {exc}"
            raise DesktopFilesystemError(message) from exc

    def _root(self, root_id: str) -> tuple[Path, int]:
        if self._closed:
            message = "Local file access is closed."
            raise DesktopFilesystemError(message)
        try:
            return self._roots[root_id]
        except (KeyError, TypeError) as exc:
            message = "Unknown local folder."
            raise DesktopFilesystemError(message) from exc

    @staticmethod
    def _relative(path: str) -> Path:
        if not isinstance(path, str) or "\x00" in path:
            message = "Invalid local path."
            raise DesktopFilesystemError(message)
        relative = Path(path)
        if relative.is_absolute() or ".." in relative.parts:
            message = "Path must stay within its local folder."
            raise DesktopFilesystemError(message)
        return relative

    def list_folders(self) -> dict[str, object]:
        """Return stable IDs and display paths for pinned folders.

        The caller (the bridge, which knows the command envelope) trims this further to fit the
        inline reply budget.
        """
        if self._closed:
            message = "Local file access is closed."
            raise DesktopFilesystemError(message)
        return {
            "folders": [
                {"id": root_id, "name": path.name, "path": str(path)} for root_id, (path, _) in self._roots.items()
            ],
        }

    def list_directory(self, root_id: str, path: str = ".") -> dict[str, object]:
        """List at most 200 direct entries without following links.

        The caller (the bridge, which knows the command envelope) trims this further to fit the
        inline reply budget.
        """
        _, root_fd = self._root(root_id)
        relative = self._relative(path)
        try:
            with open_directory_within_root(root_fd, relative) as directory:
                with os.scandir(directory) as scan:
                    names = heapq.nsmallest(_MAX_ENTRIES + 1, scan, key=lambda entry: entry.name)
                entries: list[dict[str, str]] = []
                for entry in names[:_MAX_ENTRIES]:
                    try:
                        mode = entry.stat(follow_symlinks=False).st_mode
                    except FileNotFoundError:
                        # The entry vanished between the scan and this stat; skip it, not the rest.
                        continue
                    kind = (
                        "directory"
                        if stat.S_ISDIR(mode)
                        else "file"
                        if stat.S_ISREG(mode)
                        else "symlink"
                        if stat.S_ISLNK(mode)
                        else "other"
                    )
                    entries.append({"name": entry.name, "type": kind})
                return {"entries": entries, "truncated": len(names) > _MAX_ENTRIES}
        except (OSError, ValueError) as exc:
            message = f"Cannot list local directory: {exc}"
            raise DesktopFilesystemError(message) from exc

    def read_file(self, root_id: str, path: str, offset: int = 0) -> dict[str, object]:
        """Read one bounded UTF-8 chunk from a regular file.

        The caller (the bridge, which knows the command envelope) trims this further to fit the
        inline reply budget.
        """
        _, root_fd = self._root(root_id)
        relative = self._relative(path)
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            message = "File offset must be a nonnegative integer."
            raise DesktopFilesystemError(message)
        try:
            with open_regular_file_within_root(root_fd, relative) as descriptor:
                data = os.pread(descriptor, _MAX_READ_BYTES + 1, offset)
                chunk = data[:_MAX_READ_BYTES]
                while True:
                    try:
                        decoded = chunk.decode("utf-8")
                        break
                    except UnicodeDecodeError as exc:
                        if exc.reason != "unexpected end of data" or len(data) <= len(chunk):
                            message = "File must contain valid UTF-8 text."
                            raise DesktopFilesystemError(message) from exc
                        chunk = chunk[: exc.start]
                if any((byte < 32 and byte not in (9, 10, 13)) or byte == 127 for byte in chunk):
                    message = "Binary files cannot be read."
                    raise DesktopFilesystemError(message)
                next_offset = offset + len(chunk)
                eof = len(data) <= _MAX_READ_BYTES and next_offset == offset + len(data)
                return {
                    "text": decoded,
                    "offset": offset,
                    "next_offset": next_offset,
                    "eof": eof,
                    "truncated": not eof,
                }
        except (OSError, ValueError, OverflowError) as exc:
            if isinstance(exc, DesktopFilesystemError):
                raise
            message = f"Cannot read local file: {exc}"
            raise DesktopFilesystemError(message) from exc

    def _match_upload_root(self, candidate: Path) -> tuple[Path, int, Path] | None:
        """Match symlinked ancestor prefixes up to an allowed root while rejecting internal or subdirectory symlinks."""
        roots_by_canonical = dict(self._roots.values())
        for prefix in candidate.parents:
            if (root_fd := roots_by_canonical.get(prefix)) is not None:
                return prefix, root_fd, candidate.relative_to(prefix)
        matched: tuple[Path, int, Path] | None = None
        for prefix in reversed(candidate.parents):
            if matched is not None and prefix.is_symlink():
                break
            try:
                resolved_prefix = prefix.resolve(strict=True)
            except (OSError, RuntimeError):
                if matched is not None:
                    break
                continue
            if (root_fd := roots_by_canonical.get(resolved_prefix)) is not None:
                matched = (resolved_prefix, root_fd, candidate.relative_to(prefix))
        return matched

    def resolve_upload_source(self, raw_path: str) -> _DesktopUploadSource:
        """Resolve one absolute local path inside a pinned desktop folder without following symlinks."""
        if self._closed:
            message = "Local file access is closed."
            raise DesktopFilesystemError(message)
        if not self._roots:
            message = "Desktop browser upload requires at least one allowed local folder."
            raise DesktopFilesystemError(message)
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            message = "Invalid local upload path."
            raise DesktopFilesystemError(message)
        raw = Path(raw_path)
        if ".." in raw.parts:
            message = "Desktop upload path must be a clean absolute path inside an allowed folder."
            raise DesktopFilesystemError(message)
        try:
            candidate = raw.expanduser()
        except RuntimeError as exc:
            message = f"Invalid local upload path: {exc}"
            raise DesktopFilesystemError(message) from exc
        if not candidate.is_absolute() or ".." in candidate.parts:
            message = "Desktop upload path must be a clean absolute path inside an allowed folder."
            raise DesktopFilesystemError(message)
        matched = self._match_upload_root(candidate)
        if matched is None or not matched[2].parts:
            message = f"Desktop upload path {raw_path!r} is outside the allowed local folders."
            raise DesktopFilesystemError(message)
        canonical_root, root_fd, relative = matched
        try:
            with open_regular_file_within_root(root_fd, relative):
                pass
        except (OSError, ValueError) as exc:
            message = f"Cannot upload local file {raw_path!r}: {exc}"
            raise DesktopFilesystemError(message) from exc
        return _DesktopUploadSource(
            root_fd=root_fd,
            relative=relative,
            display_path=str(canonical_root / relative),
        )

    def close(self) -> None:
        """Release every pinned folder descriptor."""
        if self._closed:
            return
        self._closed = True
        for _, descriptor in self._roots.values():
            os.close(descriptor)
        self._roots.clear()
