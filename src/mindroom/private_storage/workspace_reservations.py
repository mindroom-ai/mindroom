"""Track private directories created solely to provide worker mount sources."""

from __future__ import annotations

import json
import os
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.file_locks import advisory_file_lock
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = [
    "directory_is_missing",
    "instance_is_mount_only",
    "prepare_workspace",
    "private_instance_lock",
    "reserve_workspace_for_setup",
    "workspace_export",
    "workspace_initialization",
    "workspace_needs_setup",
]


@contextmanager
def private_instance_lock(base: Path) -> Iterator[None]:
    """Serialize owner creation, mount preparation and first workspace setup."""
    with advisory_file_lock(base / "tracking" / ".mindroom-private-instance.lock"):
        yield


def _marker(agent_root: Path) -> Path:
    return Path("tracking") / agent_root.parent / f".workspace-reserved-{agent_root.name}"


def _read_reservation(base: Path, agent_root: Path) -> frozenset[str]:
    msg = "Invalid workspace reservation"
    try:
        pending = json.loads(read_regular_file_within_root(base, _marker(agent_root)))
    except FileNotFoundError:
        return frozenset()
    except (ValueError, RecursionError) as exc:
        raise OSError(msg) from exc
    if not isinstance(pending, list) or not all(isinstance(path, str) for path in pending):
        raise OSError(msg)
    return frozenset(pending)


def _write_reservation(base: Path, agent_root: Path, pending: frozenset[str]) -> None:
    marker = _marker(agent_root)
    with open_directory_within_root(base, marker.parent) as directory:
        if pending:
            atomic_write_bytes_at(directory, marker.name, json.dumps(sorted(pending)).encode())
        else:
            os.unlink(marker.name, dir_fd=directory)
        os.fsync(directory)


def instance_is_mount_only(base: Path, agent_root: Path) -> bool:
    """An agent directory created solely for mounting is not a workspace-backed instance."""
    return "." in _read_reservation(base, agent_root)


def _workspace_paths(base: Path, root: Path) -> tuple[Path, Path]:
    relative = root.relative_to(base)
    agent_root = Path(*relative.parts[:3])  # private_instances/<worker>/<agent>
    return agent_root, relative.relative_to(agent_root)


def workspace_needs_setup(base: Path, root: Path) -> bool:
    """Check an already resolved workspace, including one created solely as a private mount source."""
    if not root.is_dir():
        return True
    base = base.resolve()
    if not root.is_relative_to(base / "private_instances"):
        return False
    agent_root, workspace = _workspace_paths(base, root)
    return not _read_reservation(base, agent_root).isdisjoint(_prefixes(workspace))


def _prefixes(workspace: Path) -> set[str]:
    return {path.as_posix() for path in (workspace, *workspace.parents)}


@contextmanager
def workspace_initialization(base: Path, root: Path) -> Iterator[None]:
    """Keep first setup and reservation release together, even if mount preparation wins the lock."""
    if not workspace_needs_setup(base, root):
        yield
        return
    base = base.resolve()
    agent_root, workspace = _workspace_paths(base, root)
    with private_instance_lock(base):
        yield
        pending = _read_reservation(base, agent_root)
        remaining = pending - _prefixes(workspace)
        if remaining != pending:
            _write_reservation(base, agent_root, remaining)


def directory_is_missing(base: Path, relative: Path) -> bool:
    """Only absence permits preparation, not a file, link, or unreadable path."""
    try:
        with open_directory_within_root(base, relative):
            return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def reserve_workspace_for_setup(base: Path, root: Path) -> None:
    """Reserve an owner-backed cold workspace before committing writes that may create it."""
    if root.is_dir():
        return
    base = base.resolve()
    agent_root, _ = _workspace_paths(base, root)
    with private_instance_lock(base):
        _reserve_missing_prefixes(base, agent_root, root.relative_to(base))


@contextmanager
def workspace_export(base: Path, root: Path, owns_workspace: Callable[[], bool]) -> Iterator[int]:
    """Open an export without setup, reserving and publishing only for a recorded owner."""
    base = base.resolve()
    agent_root, workspace = _workspace_paths(base, root)
    relative = agent_root / workspace
    create = not root.is_dir()
    with ExitStack() as opened:
        with private_instance_lock(base) if create else nullcontext():
            if create and owns_workspace():
                _reserve_missing_prefixes(base, agent_root, relative)
            directory = opened.enter_context(open_directory_within_root(base, relative, create=create, mode=0o700))
        yield directory
        if instance_is_mount_only(base, agent_root):
            with private_instance_lock(base):
                pending = _read_reservation(base, agent_root)
                if "." in pending and owns_workspace():
                    with open_directory_within_root(base, relative) as current:
                        if os.path.samestat(os.fstat(directory), os.fstat(current)):
                            _write_reservation(base, agent_root, pending - {"."})


def prepare_workspace(base: Path, agent_root: Path, workspace: Path) -> None:
    """Record the missing prefixes and then create them under the caller's identity lock."""
    if _reserve_missing_prefixes(base, agent_root, workspace):
        with open_directory_within_root(base, workspace, create=True, mode=0o700):
            pass


def _reserve_missing_prefixes(base: Path, agent_root: Path, workspace: Path) -> bool:
    missing: set[str] = set()
    for path in (workspace, *workspace.parents):
        if not path.is_relative_to(agent_root) or not directory_is_missing(base, path):
            break
        missing.add(path.relative_to(agent_root).as_posix())
    if missing:
        pending = _read_reservation(base, agent_root)
        if not missing.issubset(pending):
            _write_reservation(base, agent_root, pending | missing)
    return bool(missing)
