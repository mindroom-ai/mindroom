"""Descriptor-relative file exchange for explicit shell calls."""

from __future__ import annotations

import base64
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.atomic_file import AtomicFileCleanupError, atomic_write_file_at
from mindroom.inline_byte_limits import MAX_MEDIA_BYTES, MAX_TOTAL_MEDIA_BYTES
from mindroom.path_confinement import open_directory_within_root, open_regular_file_within_root
from mindroom.workers.protocol import WorkerFile, WorkerFileBatch

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

__all__ = ["command_workspace", "encode_workspace_files", "publish_workspace_files", "require_new_files"]


@contextmanager
def command_workspace(root: Path) -> Iterator[int]:
    """Open the authorized root, rejecting links in its entire absolute path."""
    if not root.is_absolute() or root == Path(root.anchor):
        msg = "An authorized agent workspace is required for file transfer."
        raise ValueError(msg)
    with open_directory_within_root(Path(root.anchor), root.relative_to(root.anchor)) as workspace:
        yield workspace


def encode_workspace_files(workspace: int, paths: Sequence[str]) -> WorkerFileBatch:
    """Read bounded regular files without following links, retaining exact bytes including empty files."""
    encoded = []
    remaining = MAX_TOTAL_MEDIA_BYTES
    for path in paths:
        try:
            with open_regular_file_within_root(workspace, path) as fd:
                info = os.fstat(fd)
                limit = min(remaining, MAX_MEDIA_BYTES)
                if info.st_nlink != 1 or info.st_size > limit:
                    msg = "File is linked or exceeds its transfer limit."
                    raise ValueError(msg)  # noqa: TRY301 - report the rejected relative path
                with os.fdopen(os.dup(fd), "rb") as file:
                    data = file.read(limit + 1)
                if len(data) > limit:
                    msg = "File exceeds its transfer limit."
                    raise ValueError(msg)  # noqa: TRY301 - report the rejected relative path
        except (OSError, ValueError) as exc:
            msg = f"Cannot read transfer file {path!r}: missing, unsafe, or over its size limit."
            raise ValueError(msg) from exc
        remaining -= len(data)
        encoded.append(WorkerFile(path=path, data=base64.b64encode(data).decode("ascii")))
    return WorkerFileBatch(files=encoded)


def require_new_files(workspace: int, paths: Sequence[str]) -> None:
    """Refuse existing destinations, including dangling links, before staging or starting a command."""
    for path in paths:
        relative = Path(path)
        try:
            with open_directory_within_root(workspace, relative.parent) as directory:
                os.stat(relative.name, dir_fd=directory, follow_symlinks=False)
        except FileNotFoundError:
            continue
        msg = f"Transfer destination {path!r} already exists."
        raise ValueError(msg)


def publish_workspace_files(workspace: int, data: Mapping[str, bytes]) -> None:
    """Publish without replacement; if later publication fails, report the files already created."""
    written = []
    for path, payload in data.items():
        relative = Path(path)
        try:
            with (
                open_directory_within_root(workspace, relative.parent, create=True, mode=0o700) as directory,
                atomic_write_file_at(directory, relative.name, replace=False) as file,
            ):
                file.write(payload)
        except AtomicFileCleanupError as exc:
            written.append(repr(path))
            msg = f"Temporary transfer link cleanup failed for {path!r}; already published {', '.join(written)}."
            raise ValueError(msg) from exc
        except (OSError, ValueError) as exc:
            partial = f"; already published {', '.join(written)}" if written else ""
            msg = f"Cannot publish transfer file {path!r}: destination exists or is not writable{partial}."
            raise ValueError(msg) from exc
        written.append(repr(path))
