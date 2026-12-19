"""Filesystem operations for mount-only workspaces, authorized and serialized by the identity store."""

from __future__ import annotations

import os
from pathlib import Path

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.path_confinement import open_directory_within_root

__all__ = ["activate_workspace", "directory_is_missing", "prepare_workspace", "workspace_is_reserved"]


def _marker(agent_root: Path) -> Path:
    return Path("tracking") / agent_root.parent / f".workspace-reserved-{agent_root.name}"


def workspace_is_reserved(base: Path, agent_root: Path) -> bool:
    """Check primary tracking without reading anything workers write; agent_root is storage-relative."""
    marker = _marker(agent_root)
    try:
        with open_directory_within_root(base, marker.parent) as directory:
            os.stat(marker.name, dir_fd=directory, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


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
    """Prepare a missing leaf under the identity lock, recording any new mount-only instance first."""
    if directory_is_missing(base, agent_root):
        try:
            with open_directory_within_root(base, Path("agent_state") / agent_root):
                pass  # A real state-only instance must not acquire a reservation.
        except FileNotFoundError:
            marker = _marker(agent_root)
            with open_directory_within_root(base, marker.parent) as directory:
                atomic_write_bytes_at(directory, marker.name, b"")
                os.fsync(directory)
        except OSError:
            return  # Do not create a root when the agent's state is uncertain.
    with open_directory_within_root(base, workspace, create=True, mode=0o700):
        pass


def activate_workspace(base: Path, agent_root: Path, anchor: Path) -> None:
    """Establish the real agent root and release any reservation, all under the identity lock."""
    if directory_is_missing(base, anchor):
        with open_directory_within_root(base, anchor, create=True, mode=0o700):
            pass
    marker = _marker(agent_root)
    with open_directory_within_root(base, marker.parent) as directory:
        try:
            os.unlink(marker.name, dir_fd=directory)
        except FileNotFoundError:
            return
        os.fsync(directory)
