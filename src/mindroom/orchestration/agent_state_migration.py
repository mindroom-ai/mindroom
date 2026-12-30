"""Storage v2 bridge: copy primary agent state out of the worker mount trees once."""

from __future__ import annotations

import os
import re
import shutil
import stat
import sys
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.browser.profile_locks import CHROMIUM_SINGLETON_LOCK_NAMES
from mindroom.config.agent import is_reserved_private_root_part
from mindroom.constants import AGENT_STATE_MIGRATION_RECEIPT, AGENT_STATE_MIGRATION_STAGING
from mindroom.path_confinement import (
    OS_NOISE_ENTRY_NAMES,
    linux_mounts,
    open_directory_within_root,
    open_durable_directory_within_root,
    open_regular_file_at,
    read_regular_file_within_root,
)
from mindroom.private_storage.legacy_private_storage import is_preserved_private_storage_alias
from mindroom.storage_format import StorageFormatError, check_storage_format
from mindroom.workspaces import linked_agents_directory

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from mindroom.constants import RuntimePaths
    from mindroom.path_confinement import LinuxMount
    from mindroom.storage_format import VolumeFormatStatus

__all__ = [
    "agent_state_prerequisites_error",
    "migrate_agent_state",
    "needs_agent_state_migration",
]

_RECEIPT_PAYLOAD = b'{"version": 2}\n'
_AGENT_STATE_ROOT = AGENT_STATE_MIGRATION_STAGING.parent
_NONREGULAR = "expected a regular file or directory, not a symlink or special file"
_CHUNK_BYTES = 1 << 20
# preflight._archive_sessions renames the sessions directory using uuid4().hex.
_SESSION_ARCHIVE_NAME = re.compile(r"sessions\.incompatible-[0-9a-f]{32}")
# Other state-root authority entries are not reserved private workspace names.
_LEGACY_AUTHORITY_ENTRIES = {"agent_modes.json", "agent_modes.lock"}


def _agent_state_migration_complete(storage_root: Path) -> bool:
    """A committed receipt closes the legacy namespace even if another migration withholds the format stamp."""
    try:
        payload = read_regular_file_within_root(storage_root, AGENT_STATE_MIGRATION_RECEIPT, max_bytes=1024)
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        raise _migration_error(str(exc)) from exc
    if payload != _RECEIPT_PAYLOAD:
        msg = f"invalid completion receipt {AGENT_STATE_MIGRATION_RECEIPT}"
        raise _migration_error(msg)
    return True


def needs_agent_state_migration(
    runtime_paths: RuntimePaths,
    *,
    initial_statuses: tuple[VolumeFormatStatus, ...] | None = None,
) -> bool:
    """Validate the storage format and workspace boundaries before deciding whether to relocate state."""
    primary, *_ = initial_statuses or check_storage_format(runtime_paths)
    try:
        _check_workspace_namespaces(primary.root)
    except (OSError, ValueError) as exc:
        msg = f"Invalid workspace namespace: {exc}"
        raise StorageFormatError(msg) from exc
    return not primary.v2_converged and not _agent_state_migration_complete(primary.root)


def migrate_agent_state(storage_root: Path) -> None:
    """Run under the primary startup lock, with the previous primary and its workers stopped.

    Move only paths reserved for released primary writers, regardless of the current workspace configuration.
    Leave every other path in place. Never open a legacy database here, even for inspection.
    """
    storage_root = storage_root.resolve()
    if _agent_state_migration_complete(storage_root):
        return
    storage_root.mkdir(parents=True, exist_ok=True)
    try:
        with open_directory_within_root(storage_root) as root:
            mounts = linux_mounts() if sys.platform == "linux" else []
            linked_agents = _check_workspace_namespaces(storage_root, mounts=mounts)
            selected = _preflight(storage_root, root, linked_agents, frozenset(mount.mountpoint for mount in mounts))
            with open_durable_directory_within_root(root, AGENT_STATE_MIGRATION_STAGING, mode=0o700) as staging:
                # A crash before publication can leave a partial payload here, never in the final destination.
                with suppress(FileNotFoundError):
                    os.unlink("payload", dir_fd=staging)
                for relative in selected:
                    source_root: Path | int = root
                    source_parent = relative.parent
                    if linked_agents is not None and relative.parts[0] == "agents":
                        source_root, source_parent = linked_agents, source_parent.relative_to("agents")
                    with (
                        open_directory_within_root(source_root, source_parent) as source,
                        open_durable_directory_within_root(
                            root,
                            _AGENT_STATE_ROOT / relative.parent,
                            mode=0o700,
                        ) as destination,
                    ):
                        _move_entry(staging, source, destination, relative)
                        os.fsync(source)
            with open_directory_within_root(root, _AGENT_STATE_ROOT) as state:
                os.rmdir(AGENT_STATE_MIGRATION_STAGING.name, dir_fd=state)
                os.fsync(state)
            with open_durable_directory_within_root(root, AGENT_STATE_MIGRATION_RECEIPT.parent, mode=0o700) as tracking:
                atomic_write_bytes_at(tracking, AGENT_STATE_MIGRATION_RECEIPT.name, _RECEIPT_PAYLOAD)
                os.fsync(tracking)
    except (OSError, ValueError) as exc:
        raise _migration_error(str(exc)) from exc


def agent_state_prerequisites_error(blockers: Sequence[str]) -> StorageFormatError:
    """Explain why startup cannot relocate or open v2 agent state."""
    return StorageFormatError("Agent state v2 migration prerequisites did not converge:\n" + "\n".join(blockers))


def _migration_error(detail: str) -> StorageFormatError:
    return StorageFormatError(
        f"Agent state v2 migration blocked: {detail}. Stop old primaries and runners, then inspect or restore "
        "the listed legacy entry before retrying.",
    )


def _entries(directory: int) -> list[str]:
    return sorted(os.listdir(directory))


def _entry(directory: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _reject(relative: Path, detail: str) -> NoReturn:
    msg = f"{relative}: {detail}"
    raise ValueError(msg)


def _preflight(storage_root: Path, root: int, linked_agents: Path | None, mounts: frozenset[Path]) -> list[Path]:
    """Find and validate every selected tree before changing anything in the source or destination."""
    selected: list[Path] = []

    def mount_checker(base: Path, directory: int, prefix: Path = Path()) -> Callable[[Path, os.stat_result], None]:
        device = os.fstat(directory).st_dev

        def check(relative: Path, info: os.stat_result) -> None:
            child = relative.relative_to(prefix)
            # The linked namespace itself may be a separate volume; its descendants may not cross mounts.
            if child.parts and (info.st_dev != device or base / child in mounts):
                _reject(relative, "nested mount in agent state migration")

        return check

    check_mount = mount_checker(storage_root, root)
    for namespace in (Path("agents"), Path("private_instances")):
        if (info := _entry(root, namespace.name)) is not None:
            linked = linked_agents if namespace == Path("agents") else None
            directory_context = (
                open_directory_within_root(linked) if linked else open_directory_within_root(root, namespace)
            )
            with directory_context as directory:
                check_source = mount_checker(linked, directory, namespace) if linked else check_mount
                selected.extend(_scan_namespace(storage_root, directory, ((namespace, info),), check_source))
    # Include the stale staging payload: it is the first entry the migration may unlink.
    _scan_destination(root, AGENT_STATE_MIGRATION_STAGING / "payload", check_mount)
    for relative in selected:
        _scan_destination(root, _AGENT_STATE_ROOT / relative, check_mount)
    return selected


def _check_workspace_namespaces(storage_root: Path, *, mounts: list[LinuxMount] | None = None) -> Path | None:
    if (storage_root / "private_instances").is_symlink():
        _reject(Path("private_instances"), "workspace namespace must be a directory without symlinks")
    return linked_agents_directory(storage_root, mounts=mounts)


def _scan_destination(root: int, path: Path, check_mount: Callable[[Path, os.stat_result], None]) -> None:
    """Check existing destination ancestors and contents without creating anything."""
    with ExitStack() as directories:
        relative = Path()
        for name in path.parent.parts:
            info = _entry(root, name)
            if info is None:
                return
            relative /= name
            check_mount(relative, info)
            root = directories.enter_context(open_directory_within_root(root, name))
        if _entry(root, path.name) is not None:
            _scan_tree(root, path, check_mount)


def _scan_namespace(
    storage_root: Path,
    directory: int,
    ancestors: tuple[tuple[Path, os.stat_result], ...],
    check_mount: Callable[[Path, os.stat_result], None],
) -> Iterator[Path]:
    relative = ancestors[-1][0]
    for name in _entries(directory):
        path = relative / name
        info = _require_entry(directory, path)
        if _is_inert_namespace_entry(name, info):
            continue  # Includes historical owner records, lock files and interrupted JSON writes.
        if relative == Path("private_instances") and stat.S_ISLNK(info.st_mode):
            if not is_preserved_private_storage_alias(storage_root, storage_root / path):
                _reject(path, "unverified symlink in the private instance namespace")
            continue
        with open_directory_within_root(directory, name) as child:
            lineage = (*ancestors, (path, info))
            if relative == Path("private_instances"):
                yield from _scan_namespace(storage_root, child, lineage, check_mount)
                continue
            selected = [entry for entry in _entries(child) if _is_legacy_agent_state(child, entry)]
            if not selected:
                continue
            for ancestor, ancestor_info in lineage:
                check_mount(ancestor, ancestor_info)
            for entry in selected:
                _scan_tree(child, path / entry, check_mount)
                yield path / entry


def _is_inert_namespace_entry(name: str, info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) or (name in OS_NOISE_ENTRY_NAMES and stat.S_ISDIR(info.st_mode))


def _scan_tree(directory: int, relative: Path, check_mount: Callable[[Path, os.stat_result], None]) -> None:
    info = _require_entry(directory, relative)
    check_mount(relative, info)
    if stat.S_ISDIR(info.st_mode):
        with open_directory_within_root(directory, relative.name) as child:
            for name in _entries(child):
                _scan_tree(child, relative / name, check_mount)
    elif not stat.S_ISREG(info.st_mode) and not _is_chromium_lock(relative, info):
        _reject(relative, _NONREGULAR)


def _is_chromium_lock(relative: Path, info: os.stat_result) -> bool:
    if relative.parts[0] not in {"agents", "private_instances"}:
        return False  # This exception applies only to legacy source trees.
    scope_depth = 2 if relative.parts[0] == "agents" else 3
    return (
        len(relative.parts) == scope_depth + 3
        and relative.parts[-3] == "browser-profiles"
        and relative.name in CHROMIUM_SINGLETON_LOCK_NAMES
        and stat.S_ISLNK(info.st_mode)
    )


def _is_legacy_agent_state(source: int, name: str) -> bool:
    if is_reserved_private_root_part(name):
        return name not in _LEGACY_AUTHORITY_ENTRIES
    if not _SESSION_ARCHIVE_NAME.fullmatch(name):
        return False
    info = _entry(source, name)
    return info is not None and stat.S_ISDIR(info.st_mode)


def _require_entry(source: int, relative: Path) -> os.stat_result:
    info = _entry(source, relative.name)
    if info is None:
        _reject(relative, "legacy entry disappeared during migration")
    return info


def _move_entry(staging: int, source: int, destination: int, relative: Path) -> None:
    name = relative.name
    info = _require_entry(source, relative)
    if stat.S_ISDIR(info.st_mode):
        with (
            open_directory_within_root(source, name) as child,
            open_durable_directory_within_root(destination, name, mode=0o700) as target,
        ):
            for entry in _entries(child):
                _move_entry(staging, child, target, relative / entry)
            os.fsync(child)
        current = _entry(source, name)
        if current is None or not os.path.samestat(current, info):
            _reject(relative, "legacy directory changed during migration")
        os.rmdir(name, dir_fd=source)
        return
    if stat.S_ISREG(info.st_mode):
        _copy_file(staging, source, destination, relative, info)
    elif not _is_chromium_lock(relative, info):
        _reject(relative, _NONREGULAR)
    _unlink_copied(source, relative, info)


def _copy_file(staging: int, source: int, destination: int, relative: Path, info: os.stat_result) -> None:
    name = relative.name
    with os.fdopen(open_regular_file_at(source, name), "rb") as reader:
        if not _unchanged(info, os.fstat(reader.fileno())):
            _reject(relative, "legacy file changed before copying")
        target = _entry(destination, name)
        if target is None:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            with os.fdopen(open_regular_file_at(staging, "payload", flags), "wb") as writer:
                shutil.copyfileobj(reader, writer, length=_CHUNK_BYTES)
                writer.flush()
                os.fchmod(writer.fileno(), stat.S_IMODE(info.st_mode) & 0o777)
                os.utime(writer.fileno(), ns=(info.st_atime_ns, info.st_mtime_ns))
                os.fsync(writer.fileno())
            if not _unchanged(info, os.fstat(reader.fileno())):
                _reject(relative, "legacy file changed while copying")
            os.rename("payload", name, src_dir_fd=staging, dst_dir_fd=destination)
            os.fsync(staging)
        else:
            # A crash between publication and cleanup leaves both files. Anything but an identical, single-link
            # destination is a conflict; never overwrite primary state or delete differing legacy bytes.
            if os.path.samestat(target, info):
                _reject(relative, "legacy source and primary destination refer to the same file")
            if not stat.S_ISREG(target.st_mode) or target.st_nlink != 1 or target.st_size != info.st_size:
                _reject(relative, "existing primary destination conflicts with legacy state")
            with os.fdopen(open_regular_file_at(destination, name), "rb") as existing:
                while chunk := reader.read(_CHUNK_BYTES):
                    if existing.read(_CHUNK_BYTES) != chunk:
                        _reject(relative, "existing primary destination conflicts with legacy state")
        os.fsync(destination)


def _unchanged(before: os.stat_result, after: os.stat_result) -> bool:
    return _file_fingerprint(before) == _file_fingerprint(after)


def _file_fingerprint(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _unlink_copied(source: int, relative: Path, info: os.stat_result) -> None:
    current = _entry(source, relative.name)
    if current is None or not _unchanged(info, current):
        _reject(relative, "legacy file changed before cleanup")
    os.unlink(relative.name, dir_fd=source)
