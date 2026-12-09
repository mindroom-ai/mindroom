"""Storage v2 bridge: copy primary agent state out of the worker mount trees once."""

from __future__ import annotations

import os
import shutil
import stat
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.config.agent import is_reserved_private_root_part
from mindroom.logging_config import get_logger
from mindroom.path_confinement import (
    OS_NOISE_ENTRY_NAMES,
    open_directory_within_root,
    open_durable_directory_within_root,
    open_regular_file_at,
    read_regular_file_within_root,
)
from mindroom.private_storage.legacy_private_storage_aliases import is_verified_private_instance_alias
from mindroom.private_storage.private_instance_identity_store import (
    PRIVATE_INSTANCE_RECORD_FILENAME,
    decode_private_instance_record,
    parse_private_instance_identity_payload,
    validate_private_instance_identity,
)
from mindroom.storage_format import StorageFormatError
from mindroom.tool_system.worker_routing import private_root_name

if TYPE_CHECKING:
    from mindroom.config.main import Config

__all__ = ["agent_state_migration_complete", "migrate_agent_state"]

_RECEIPT = Path("tracking/agent_state_migrated.json")
_RECEIPT_PAYLOAD = b'{"version": 2}\n'
_STAGING = Path("agent_state/.migration-v2")
_CHUNK_BYTES = 1 << 20
logger = get_logger(__name__)


def agent_state_migration_complete(storage_root: Path) -> bool:
    """A committed receipt closes the legacy namespace even if another migration withholds the format stamp."""
    try:
        payload = read_regular_file_within_root(storage_root, _RECEIPT, max_bytes=1024)
    except FileNotFoundError:
        return False
    except (OSError, ValueError) as exc:
        raise _migration_error(str(exc)) from exc
    if payload != _RECEIPT_PAYLOAD:
        msg = f"invalid completion receipt {_RECEIPT}"
        raise _migration_error(msg)
    return True


def migrate_agent_state(storage_root: Path, config: Config | None = None) -> None:
    """Run under the primary startup lock, with the previous primary and its workers stopped.

    Before config, move shared state and known private state. Once private workspace paths are available, move
    the remaining private state and seal both passes. Never open a legacy database here, even for inspection.
    """
    storage_root = storage_root.resolve()
    if agent_state_migration_complete(storage_root):
        return
    storage_root.mkdir(parents=True, exist_ok=True)
    try:
        with open_directory_within_root(storage_root) as root:
            with open_durable_directory_within_root(root, _STAGING, mode=0o700) as staging:
                # A crash before publication can leave a partial payload here, never in the final destination.
                with suppress(FileNotFoundError):
                    os.unlink("payload", dir_fd=staging)
                if config is None:
                    _migrate_shared(root, staging)
                _migrate_private(storage_root, root, staging, config)
            with open_directory_within_root(root, _STAGING.parent) as state:
                os.rmdir(_STAGING.name, dir_fd=state)
                os.fsync(state)
            if config is not None:
                with open_durable_directory_within_root(root, _RECEIPT.parent, mode=0o700) as tracking:
                    atomic_write_bytes_at(tracking, _RECEIPT.name, _RECEIPT_PAYLOAD)
                    os.fsync(tracking)
    except (OSError, ValueError) as exc:
        raise _migration_error(str(exc)) from exc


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


def _migrate_shared(root: int, staging: int) -> None:
    if _entry(root, "agents") is None:
        return
    with open_directory_within_root(root, "agents") as agents:
        for name in sorted(set(_entries(agents)) - OS_NOISE_ENTRY_NAMES):
            relative = Path("agents", name)
            with open_directory_within_root(agents, name) as source:
                _move_entries(root, staging, source, relative, set(_entries(source)) - {"workspace"})


def _migrate_private(storage_root: Path, root: int, staging: int, config: Config | None) -> None:
    if _entry(root, "private_instances") is None:
        return
    aliases: list[Path] = []
    with open_directory_within_root(root, "private_instances") as instances:
        for name in sorted(set(_entries(instances)) - OS_NOISE_ENTRY_NAMES):
            relative = Path("private_instances", name)
            info = _entry(instances, name)
            if info is not None and stat.S_ISLNK(info.st_mode):
                aliases.append(storage_root / relative)
                continue
            with open_directory_within_root(instances, name) as scope:
                if config is None:
                    _promote_owner(storage_root, root, scope, relative)
                _migrate_private_scope(root, staging, scope, relative, config)
    # The historical requester-key bridge can leave verified sibling aliases. Never traverse them for data.
    for alias in aliases:
        if not is_verified_private_instance_alias(storage_root, alias):
            _reject(alias, "unverified symlink in the private instance namespace")


def _migrate_private_scope(root: int, staging: int, scope: int, relative: Path, config: Config | None) -> None:
    bookkeeping = {PRIVATE_INSTANCE_RECORD_FILENAME, ".mindroom-private-storage-migration.json"}
    for name in sorted(set(_entries(scope)) - OS_NOISE_ENTRY_NAMES - bookkeeping):
        agent = config.agents.get(name) if config is not None else None
        with open_directory_within_root(scope, name) as source:
            agent_path = relative / name
            if agent is not None and agent.private is not None:
                workspace = Path(private_root_name(name, agent.private.root))
                _move_outside_workspace(root, staging, source, agent_path, workspace.parts)
            else:
                reserved = {entry for entry in _entries(source) if is_reserved_private_root_part(entry)}
                _move_entries(root, staging, source, agent_path, reserved)


def _move_outside_workspace(root: int, staging: int, source: int, relative: Path, workspace: tuple[str, ...]) -> None:
    first, *remaining = workspace
    _move_entries(root, staging, source, relative, set(_entries(source)) - {first})
    if remaining and _entry(source, first) is not None:
        with open_directory_within_root(source, first) as child:
            _move_outside_workspace(root, staging, child, relative / first, tuple(remaining))


def _promote_owner(storage_root: Path, root: int, scope: int, relative: Path) -> None:
    name = PRIVATE_INSTANCE_RECORD_FILENAME
    info = _entry(scope, name)
    if info is None:
        return
    if not stat.S_ISREG(info.st_mode):
        _reject(relative / name, "expected a regular owner record, not a symlink or special file")
    with open_durable_directory_within_root(root, Path("tracking") / relative, mode=0o700) as tracking:
        if _entry(tracking, name) is None:
            record = relative / name
            try:
                raw = read_regular_file_within_root(scope, name, max_bytes=65536)
                identity = parse_private_instance_identity_payload(decode_private_instance_record(raw))
                validate_private_instance_identity(identity, storage_root, storage_root / relative)
            except ValueError as exc:
                logger.warning("Not promoting an invalid legacy private owner record", path=str(record), error=str(exc))
            else:
                atomic_write_bytes_at(tracking, name, raw)
        os.fsync(tracking)
    _unlink_copied(scope, relative / name, info)
    os.fsync(scope)


def _move_entries(root: int, staging: int, source: int, relative: Path, names: set[str]) -> None:
    if not names:
        return
    with open_durable_directory_within_root(root, Path("agent_state") / relative, mode=0o700) as destination:
        for name in sorted(names):
            _move_entry(staging, source, destination, relative / name)
    os.fsync(source)


def _move_entry(staging: int, source: int, destination: int, relative: Path) -> None:
    name = relative.name
    info = _entry(source, name)
    if info is None:
        _reject(relative, "legacy entry disappeared during migration")
    if stat.S_ISDIR(info.st_mode):
        with (
            open_directory_within_root(source, name) as child,
            open_durable_directory_within_root(destination, name, mode=0o700) as target,
        ):
            for entry in _entries(child):
                _move_entry(staging, child, target, relative / entry)
            os.fsync(child)
        current = _entry(source, name)
        if current is None or (current.st_dev, current.st_ino) != (info.st_dev, info.st_ino):
            _reject(relative, "legacy directory changed during migration")
        os.rmdir(name, dir_fd=source)
    elif stat.S_ISREG(info.st_mode):
        _copy_file(staging, source, destination, relative, info)
        _unlink_copied(source, relative, info)
    else:
        _reject(relative, "expected a regular file or directory, not a symlink or special file")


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
            if not stat.S_ISREG(target.st_mode) or target.st_nlink != 1 or target.st_size != info.st_size:
                _reject(relative, "existing primary destination conflicts with legacy state")
            with os.fdopen(open_regular_file_at(destination, name), "rb") as existing:
                while chunk := reader.read(_CHUNK_BYTES):
                    if existing.read(_CHUNK_BYTES) != chunk:
                        _reject(relative, "existing primary destination conflicts with legacy state")
        os.fsync(destination)


def _unchanged(before: os.stat_result, after: os.stat_result) -> bool:
    return (before.st_dev, before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
        after.st_dev,
        after.st_ino,
        after.st_mode,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    )


def _unlink_copied(source: int, relative: Path, info: os.stat_result) -> None:
    current = _entry(source, relative.name)
    if current is None or not _unchanged(info, current):
        _reject(relative, "legacy file changed before cleanup")
    os.unlink(relative.name, dir_fd=source)
