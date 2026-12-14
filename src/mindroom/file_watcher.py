"""Simple file watcher utility without external dependencies."""

from __future__ import annotations

import asyncio
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

__all__ = [
    "WATCH_SCAN_INTERVAL_SECONDS",
    "WATCH_TREE_DEBOUNCE_SECONDS",
    "tree_changed_paths",
    "tree_snapshot",
    "watch_paths",
]

logger = get_logger(__name__)
WATCH_SCAN_INTERVAL_SECONDS = 1.0
WATCH_TREE_DEBOUNCE_SECONDS = 1.0
_IGNORED_TREE_PARTS = {"__pycache__", ".ruff_cache", ".mypy_cache", ".pytest_cache", ".git"}
_IGNORED_TREE_SUFFIXES = (".pyc", ".pyo", ".swp", ".swo", "~", ".tmp")


def _paths_mtime_snapshot(paths: Iterable[Path | str]) -> dict[Path, int]:
    """Return the current mtime snapshot for one dynamic set of files.

    Missing or unreadable files snapshot as ``0`` so
    :func:`_any_watched_path_changed` can apply its missing-file policy.
    """
    snapshot: dict[Path, int] = {}
    for raw_path in paths:
        path = Path(raw_path)
        try:
            snapshot[path] = path.stat().st_mtime_ns
        except OSError:
            snapshot[path] = 0
    return snapshot


def _any_watched_path_changed(previous: dict[Path, int], current: dict[Path, int]) -> bool:
    """Return whether any watched file changed between two mtime snapshots.

    Paths that entered the set are baselined silently, and missing files
    (mtime ``0``) wait until they reappear, so a momentarily absent file during
    an editor's delete-and-rename save cannot fire a change.
    """
    return any(mtime != 0 and previous.get(path, mtime) != mtime for path, mtime in current.items())


def _any_paths_newly_missing(previous: dict[Path, int], current: dict[Path, int]) -> bool:
    """Return whether any watched file vanished (mtime dropped to ``0``) since the last scan.

    A vanish is burst activity for quiescence purposes: it defers a pending
    callback so a delete-and-recreate window is not read mid-rename, but it
    never fires a callback by itself, and a file that stays missing stops
    counting after one scan so a permanent deletion cannot defer forever.
    """
    return any(mtime == 0 and previous.get(path, 0) != 0 for path, mtime in current.items())


async def watch_paths(
    paths_provider: Callable[[], Iterable[Path | str]],
    callback: Callable[[], Awaitable[None]],
    stop_event: asyncio.Event | None = None,
) -> None:
    """Watch a dynamic set of files and call callback when any of them changes.

    ``paths_provider`` is re-evaluated every scan so the watched set can grow or
    shrink between calls (e.g. config ``!include`` files after a reload). Change
    detection follows :func:`_any_watched_path_changed`.

    The callback fires only after a quiet scan: a scan that detects changes marks
    the watcher dirty, and the callback runs on the next scan with no new changes
    and no newly vanished files. Multi-file updates (git pull, rsync) thus land
    completely before a reload reads the tree, at the cost of one extra scan
    interval of latency.

    Each scan stats every watched file, so it runs in a worker thread rather than
    on the event loop.
    """
    last_snapshot = await asyncio.to_thread(_paths_mtime_snapshot, paths_provider())
    dirty = False

    while stop_event is None or not stop_event.is_set():
        await asyncio.sleep(WATCH_SCAN_INTERVAL_SECONDS)

        try:
            current_snapshot = await asyncio.to_thread(_paths_mtime_snapshot, paths_provider())
            changed = _any_watched_path_changed(last_snapshot, current_snapshot)
            vanished = _any_paths_newly_missing(last_snapshot, current_snapshot)
            last_snapshot = current_snapshot
            if changed:
                dirty = True
            elif dirty and not vanished:
                dirty = False
                await callback()
        except Exception:
            # Don't let callback errors stop the watcher
            # The callback should handle its own errors
            logger.exception("Exception during file watcher callback - continuing to watch")


def tree_snapshot(root_path: Path) -> dict[Path, int]:
    """Return the current mtime snapshot of one directory tree's files, never entering an ignored directory."""
    snapshot: dict[Path, int] = {}
    for directory, subdirectories, names in os.walk(root_path):
        subdirectories[:] = [name for name in subdirectories if name not in _IGNORED_TREE_PARTS]
        for name in names:
            if name in _IGNORED_TREE_PARTS or name.endswith(_IGNORED_TREE_SUFFIXES) or name.startswith(".#"):
                continue
            path = Path(directory, name)
            try:
                status = path.stat()
            except OSError:
                continue
            if stat.S_ISREG(status.st_mode):
                snapshot[path] = status.st_mtime_ns
    return snapshot


def tree_changed_paths(previous: dict[Path, int], current: dict[Path, int]) -> set[Path]:
    """Return the set of paths added, removed, or modified since the last scan."""
    changed_paths = set(previous) ^ set(current)
    for path in set(previous) & set(current):
        if previous[path] != current[path]:
            changed_paths.add(path)
    return changed_paths
