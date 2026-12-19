"""Filesystem operations for mount-only workspaces, authorized and serialized by the identity store."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.path_confinement import open_directory_within_root, read_regular_file_within_root

__all__ = [
    "directory_is_missing",
    "instance_is_mount_only",
    "prepare_workspace",
    "release_workspace_reservation",
    "workspace_is_reserved",
]


def _marker(agent_root: Path) -> Path:
    return Path("tracking") / agent_root.parent / f".workspace-reserved-{agent_root.name}"


# The marker lists pending leaf paths; "." also reserves the agent root for discovery.
_AGENT_ROOT = "."


def _read_reservation(base: Path, agent_root: Path) -> frozenset[str]:
    msg = "Invalid workspace reservation"
    try:
        payload = read_regular_file_within_root(base, _marker(agent_root))
        pending = json.loads(payload)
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


def workspace_is_reserved(base: Path, agent_root: Path, leaf: str) -> bool:
    """Return whether this prepared leaf still needs primary materialization."""
    return not _read_reservation(base, agent_root).isdisjoint({_AGENT_ROOT, leaf})


def instance_is_mount_only(base: Path, agent_root: Path) -> bool:
    """A new mount-only agent root is not a workspace-backed instance."""
    return _AGENT_ROOT in _read_reservation(base, agent_root)


def directory_is_missing(base: Path, relative: Path) -> bool:
    """Only absence permits preparation, not a file, link, or unreadable path."""
    try:
        with open_directory_within_root(base, relative):
            return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def prepare_workspace(base: Path, agent_root: Path, workspace: Path) -> None:
    """Reserve a missing leaf under the identity lock before publishing it as a mount source."""
    if not directory_is_missing(base, workspace):
        return
    pending = _read_reservation(base, agent_root)
    prepared = pending | {workspace.relative_to(agent_root).as_posix()}
    if _AGENT_ROOT not in pending and directory_is_missing(base, agent_root):
        try:
            with open_directory_within_root(base, Path("agent_state") / agent_root):
                pass
        except FileNotFoundError:
            pass
        except OSError:
            return  # Do not prepare a new agent root when state is uncertain.
        prepared |= {_AGENT_ROOT}
    if prepared != pending:
        _write_reservation(base, agent_root, prepared)
    with open_directory_within_root(base, workspace, create=True, mode=0o700):
        pass


def release_workspace_reservation(base: Path, agent_root: Path, leaf: str) -> None:
    """Release the initialized leaf under the identity lock, leaving other prepared leaves pending."""
    pending = _read_reservation(base, agent_root)
    remaining = pending - {_AGENT_ROOT, leaf}
    if remaining != pending:
        _write_reservation(base, agent_root, remaining)
