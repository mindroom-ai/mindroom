"""Shared symlink and Git-metadata path policy, and descriptor-relative access below caller-authorized roots.

Resolution checks a pathname at one instant; it does not authorize a later open.
Use the descriptor helpers for local I/O that must reject links swapped after
validation. Roots are trusted caller inputs, not discovered or authorized here.

Sandbox workers write agent workspaces, so the primary treats workspace content
as untrusted: it reaches its own files there by walking from the workspace root
with these helpers, which open every component without following links, open
files non-blocking so a planted FIFO cannot stall it, and cap what they read.
"""

from __future__ import annotations

import os
import re
import stat
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from mindroom.atomic_file import atomic_write_bytes_at

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from re import Pattern

__all__ = [
    "MAX_READ_BYTES",
    "OS_NOISE_ENTRY_NAMES",
    "LinuxMount",
    "is_git_metadata_path",
    "linux_mounts",
    "mount_backing",
    "mount_backings_overlap",
    "mount_tree_backings",
    "open_directory_within_root",
    "open_durable_directory_within_root",
    "open_regular_file_at",
    "open_regular_file_within_root",
    "read_regular_file_within_root",
    "resolve_path_within_root",
    "resolve_relative_path_within_root_preserving_leaf",
    "sweep_generated_output",
    "write_file_within_root",
]

MAX_READ_BYTES = 64 << 20
# Ignore filesystem and OS metadata and placeholder entries when discovering runtime-owned state.
OS_NOISE_ENTRY_NAMES: frozenset[str] = frozenset(
    {
        "lost+found",
        ".DS_Store",
        ".Spotlight-V100",
        ".Trashes",
        ".fseventsd",
        "Thumbs.db",
        "desktop.ini",
        ".keep",
        ".gitkeep",
    },
)
# Directories a walk only passes through need search permission, not read permission.
_WALK_ONLY = getattr(os, "O_PATH", 0)


class LinuxMount(NamedTuple):
    """A mount and the subtree it exposes on its backing device."""

    device: str
    root: Path
    mountpoint: Path


def linux_mounts() -> list[LinuxMount]:
    """Read one complete Linux mount snapshot, rejecting unusable kernel metadata."""
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except (OSError, UnicodeError) as error:
        message = "Linux mount table is unreadable"
        raise ValueError(message) from error
    if not lines:
        msg = "Linux mount table is empty"
        raise ValueError(msg)
    mounts = []
    msg = "Linux mount table is malformed"
    for line in lines:
        # show_mountinfo() uses literal space separators and can emit an empty mount source.
        # Filesystem-provided sources and super options can themselves contain spaces, even at the end.
        fields = line.split(" ")
        try:
            separator = fields.index("-", 6)
        except ValueError:
            raise ValueError(msg) from None
        if (
            len(fields) - separator < 4
            or re.fullmatch(r"[0-9]+", fields[0]) is None
            or re.fullmatch(r"[0-9]+", fields[1]) is None
            or re.fullmatch(r"[0-9]+:[0-9]+", fields[2]) is None
            or fields[5] in {"", "-"}
            or "" in fields[6:separator]
            or any("\t" in field for field in fields[: separator + 2])
            or not fields[separator + 1]
            or not any(field.strip() for field in fields[separator + 3 :])
        ):
            raise ValueError(msg)
        root = fields[3]
        fs_type = fields[separator + 1]
        if fs_type == "nsfs" and re.fullmatch(r"[a-z_]+:\[[0-9]+\]", root):
            # Namespace mounts expose one kernel object, not a directory tree. The kernel prints e.g. net:[42].
            root = f"/{root}"
        mounts.append(LinuxMount(fields[2], _mount_path(root), _mount_path(fields[4])))
    return mounts


def _mount_path(field: str) -> Path:
    if not field.startswith("/") or re.search(r"\\(?![0-7]{3})", field):
        msg = "Linux mount table is malformed"
        raise ValueError(msg)
    decoded = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), field)
    path = Path(decoded)
    if ".." in path.parts or "\x00" in decoded:
        msg = "Linux mount table contains an unnormalized path"
        raise ValueError(msg)
    return path


def mount_backing(path: Path, mounts: Sequence[LinuxMount]) -> tuple[str, Path] | None:
    """Resolve a canonical path into its device and path on that device."""
    # max() keeps the first equal key; reverse mountinfo order so a later stacked mount wins.
    mount = max(
        (mount for mount in reversed(mounts) if path.is_relative_to(mount.mountpoint)),
        key=lambda entry: len(entry.mountpoint.parts),
        default=None,
    )
    return (mount.device, mount.root / path.relative_to(mount.mountpoint)) if mount else None


def mount_tree_backings(root: Path, mounts: Sequence[LinuxMount]) -> list[tuple[str, Path]]:
    """Resolve the backing paths of a canonical root and all mounts below it without walking it."""
    points = {root, *(mount.mountpoint for mount in mounts if mount.mountpoint.is_relative_to(root))}
    return [backing for point in points if (backing := mount_backing(point, mounts)) is not None]


def mount_backings_overlap(left: Sequence[tuple[str, Path]], right: Iterable[tuple[str, Path]]) -> bool:
    """Check whether either tree exposes a subtree of the other on the same device."""
    return any(
        left_device == right_device and (left_path.is_relative_to(right_path) or right_path.is_relative_to(left_path))
        for right_device, right_path in right
        for left_device, left_path in left
    )


def sweep_generated_output(
    dir_fd: int,
    *,
    name_pattern: Pattern[str],
    active_names: set[str],
    max_age_seconds: int = 24 * 3600,
    max_files: int = 64,
    recent_protect_seconds: int = 5 * 60,
) -> None:
    """Expire or evict generated regular files, protecting active and recently written entries."""
    now = time.time()
    age_cutoff = now - max_age_seconds
    recent_cutoff = now - recent_protect_seconds
    evictable: list[tuple[float, str]] = []
    protected_count = 0
    try:
        names = os.listdir(dir_fd)
    except OSError:
        return
    for name in names:
        if not name_pattern.fullmatch(name):
            continue
        try:
            st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        except OSError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        mtime = st.st_mtime
        if name in active_names or mtime >= recent_cutoff:
            protected_count += 1
        elif mtime < age_cutoff:
            with suppress(OSError):
                os.unlink(name, dir_fd=dir_fd)
        else:
            evictable.append((mtime, name))
    evictable.sort(reverse=True)
    for _, old_name in evictable[max(0, max_files - protected_count) :]:
        with suppress(OSError):
            os.unlink(old_name, dir_fd=dir_fd)


def is_git_metadata_path(path: Path) -> bool:
    """Return whether a path is a ``.git`` entry or lies beneath one.

    MindRoom runs Git in knowledge checkouts that may sit inside agent
    workspaces, and Git trusts ``.git`` contents, so agent-facing writers refuse
    these paths. That is defense in depth: code-execution tools and tools that
    accept arbitrary output paths can still write there, so the Git commands
    themselves must not trust a checkout's config.
    """
    return any(part.casefold() == ".git" for part in path.parts)


def resolve_path_within_root(
    root: Path,
    path: str | Path,
    *,
    symlinks: Literal["internal", "reject", "preserve_leaf"],
    strict: bool = False,
) -> Path:
    """Resolve a path under a trusted root using an explicit descendant-link policy.

    ``internal`` permits links whose resolved target stays inside the root.
    ``reject`` rejects all descendant links, including internal ones.
    ``preserve_leaf`` rejects linked parents but leaves the final entry untouched
    for unlink/atomic replacement, never for a subsequent following open.
    ``strict`` requires resolved components to exist; a preserved leaf is never
    resolved or checked for existence. Caller wrappers own additional input
    syntax restrictions and user-facing error messages.
    """
    lexical_root = root.expanduser()
    canonical_root = lexical_root.resolve(strict=strict)
    requested = Path(path)
    message = "Path must stay within its authorized root."
    if symlinks not in {"internal", "reject", "preserve_leaf"}:
        policy_error = f"Unknown symlink policy: {symlinks}"
        raise ValueError(policy_error)
    if symlinks == "preserve_leaf" and (requested.is_absolute() or ".." in requested.parts):
        raise ValueError(message)
    if symlinks != "internal":
        relative = requested.relative_to(canonical_root) if requested.is_absolute() else requested
        current = canonical_root
        checked_parts = relative.parts[:-1] if symlinks == "preserve_leaf" else relative.parts
        for part in checked_parts:
            current /= part
            if current.is_symlink():
                raise ValueError(message)
    candidate = canonical_root / requested
    if symlinks == "preserve_leaf" and requested.parts:
        resolved = candidate.parent.resolve(strict=strict) / candidate.name
    else:
        resolved = candidate.resolve(strict=strict)
        # Non-strict resolve suppresses ELOOP, so stat rejects loops, including ones reached through a dangling path.
        if not strict:
            with suppress(FileNotFoundError, NotADirectoryError):
                resolved.stat()
    if not resolved.is_relative_to(canonical_root):
        raise ValueError(message)
    return resolved


def resolve_relative_path_within_root_preserving_leaf(
    root: Path,
    relative_path: str | Path,
    *,
    field_name: str,
    root_label: str = "canonical root",
) -> Path:
    """Resolve one relative path under a canonical root without following the final component."""
    lexical_root = root.expanduser()
    try:
        resolved = resolve_path_within_root(lexical_root, relative_path, symlinks="preserve_leaf")
    except ValueError:
        msg = f"{field_name} must stay within the {root_label}: {lexical_root.resolve()}"
        raise ValueError(msg) from None
    return resolved if Path(relative_path) == Path() else lexical_root / relative_path


def _relative_parts(path: str | Path) -> tuple[str, ...]:
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        message = "Descriptor paths must be relative and must not contain '..'."
        raise ValueError(message)
    return relative.parts


@contextmanager
def open_directory_within_root(
    root: Path | int,
    relative_path: str | Path = Path(),
    *,
    create: bool = False,
    mode: int = 0o777,
) -> Iterator[int]:
    """Pin a directory through a no-follow walk; close owned descriptors on exit.

    A supplied root descriptor is borrowed, never closed. A supplied root path
    must already be trusted, with trusted ancestors; its final entry cannot be
    a symlink. Directory creation is relative to each pinned parent, which is
    synced after it gains a new entry. Symlink swaps cannot redirect
    traversal; arbitrary directory renames and hard links require the caller's storage
    ownership/isolation policy.
    """
    with _open_directory_within_root(root, relative_path, create=create, mode=mode, durable=False) as directory:
        yield directory


@contextmanager
def open_durable_directory_within_root(root: Path | int, relative_path: str | Path, *, mode: int) -> Iterator[int]:
    """Create and pin a directory, syncing every traversed entry even if it already existed."""
    with _open_directory_within_root(root, relative_path, create=True, mode=mode, durable=True) as directory:
        yield directory


@contextmanager
def _open_directory_within_root(
    root: Path | int,
    relative_path: str | Path,
    *,
    create: bool,
    mode: int,
    durable: bool,
) -> Iterator[int]:
    parts = _relative_parts(relative_path)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    walk_flags = flags if create else flags | _WALK_ONLY
    directory = os.dup(root) if isinstance(root, int) else os.open(root, walk_flags if parts else flags)
    try:
        for index, part in enumerate(parts, start=1):
            if create:
                created = False
                try:
                    os.mkdir(part, mode=mode, dir_fd=directory)
                except FileExistsError:
                    pass
                else:
                    created = True
                if durable:
                    os.fsync(directory)
                elif created:
                    with suppress(OSError):
                        os.fsync(directory)
            child = os.open(part, flags if index == len(parts) else walk_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        yield directory
    finally:
        os.close(directory)


def open_regular_file_at(directory_fd: int, name: str, flags: int = os.O_RDONLY, mode: int = 0o600) -> int:
    """Open one entry of a pinned directory as a regular file; the caller closes the returned descriptor.

    A file opened for writing must have no other hard link, so writing it never changes another file.
    """
    flags |= os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        descriptor = os.open(name, flags, mode, dir_fd=directory_fd)
    except FileNotFoundError:
        if not flags & os.O_CREAT or flags & os.O_EXCL:
            raise
        # macOS can return ENOENT if a concurrent no-follow open just created this entry.
        # Try the now-existing entry once, under the same descriptor and checks.
        descriptor = os.open(name, flags & ~os.O_CREAT, mode, dir_fd=directory_fd)
    status = os.fstat(descriptor)
    hard_linked = bool(flags & (os.O_WRONLY | os.O_RDWR)) and status.st_nlink > 1
    if stat.S_ISREG(status.st_mode) and not hard_linked:
        return descriptor
    os.close(descriptor)
    message = "File to write has another hard link." if hard_linked else "Path must name a regular file."
    raise ValueError(message)


@contextmanager
def open_regular_file_within_root(
    root: Path | int,
    relative_path: str | Path,
) -> Iterator[int]:
    """Open a regular file for reading without following links or blocking on a FIFO.

    Pass canonical relative paths from the resolver to allow internal links;
    pass lexical relative paths to reject them.
    """
    parts = _relative_parts(relative_path)
    if not parts:
        message = "Path must name a regular file."
        raise ValueError(message)
    with open_directory_within_root(root, Path(*parts[:-1])) as directory:
        descriptor = open_regular_file_at(directory, parts[-1])
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def read_regular_file_within_root(
    root: Path | int,
    relative_path: str | Path,
    *,
    max_bytes: int = MAX_READ_BYTES,
    truncate: bool = False,
) -> bytes:
    """Read one regular file through a no-follow walk; a file above ``max_bytes`` is refused, or cut when ``truncate``."""
    with open_regular_file_within_root(root, relative_path) as descriptor:
        if not truncate and os.fstat(descriptor).st_size > max_bytes:
            message = f"File exceeds its size limit: {relative_path}"
            raise ValueError(message)
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0 and (chunk := os.read(descriptor, min(remaining, 1 << 16))):
            chunks.append(chunk)
            remaining -= len(chunk)
    payload = b"".join(chunks)
    if len(payload) > max_bytes and not truncate:
        message = f"File exceeds its size limit: {relative_path}"
        raise ValueError(message)
    return payload[:max_bytes]


def write_file_within_root(
    root: Path,
    relative_path: str | Path,
    payload: bytes,
    *,
    file_mode: int = 0o600,
    dir_mode: int = 0o777,
    exclusive: bool = False,
) -> None:
    """Publish one file below a trusted root, creating missing directories through a no-follow walk.

    The file replaces any entry atomically; with ``exclusive`` it is created only
    when nothing exists at its name, raising ``FileExistsError`` otherwise.
    """
    parts = _relative_parts(relative_path)
    root.mkdir(parents=True, exist_ok=True)
    with open_directory_within_root(root, Path(*parts[:-1]), create=True, mode=dir_mode) as directory:
        if not exclusive:
            atomic_write_bytes_at(directory, parts[-1], payload, file_mode=file_mode)
            return
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        with os.fdopen(open_regular_file_at(directory, parts[-1], flags, file_mode), "wb") as output:
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
