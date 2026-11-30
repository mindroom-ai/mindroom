"""Prune and archive closed local days without blocking provider dispatch on compression."""

from __future__ import annotations

import gzip
import os
import re
import shutil
import stat
import tempfile
import threading
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "acquire_active_log_path",
    "maintain_request_logs",
    "release_active_log_path",
    "schedule_request_log_maintenance",
    "wait_for_request_log_maintenance",
]

logger = get_logger(__name__)
_DAILY_LOG = re.compile(r"llm-requests-(\d{4}-\d{2}-\d{2})\.jsonl(?:\.gz)?")
_TEMP_LOG = re.compile(r"\.llm-requests-\d{4}-\d{2}-\d{2}\.jsonl\.gz\..+\.tmp")
_active_lock = threading.Lock()
_active_log_paths: dict[Path, int] = {}


@dataclass(slots=True)
class _MaintenanceState:
    last_completed: tuple[date, int] | None = None
    running: bool = False
    pending: tuple[date, int] | None = None


_maintenance = threading.Condition()
_states: dict[Path, _MaintenanceState] = {}
# Remember the supplied paths only for the idle fast path, so it needs no filesystem resolution.
_aliases: dict[Path, _MaintenanceState] = {}


def _log_date(path: Path) -> date | None:
    if match := _DAILY_LOG.fullmatch(path.name):
        try:
            return date.fromisoformat(match[1])
        except ValueError:
            pass
    return None


def acquire_active_log_path(path: Path) -> None:
    """Prevent maintenance from removing the file while a request can still append to it."""
    path = path.resolve()
    with _active_lock:
        _active_log_paths[path] = _active_log_paths.get(path, 0) + 1


def release_active_log_path(path: Path, *, today: date, retention_days: int) -> None:
    """Release one request's claim and revisit a closed file when its last writer is done."""
    resolved = path.resolve()
    with _active_lock:
        if _active_log_paths[resolved] > 1:
            _active_log_paths[resolved] -= 1
            return
        del _active_log_paths[resolved]
    if (day := _log_date(path)) is not None and day < today:
        # A straddling write may have created the file after today's earlier scan.
        _schedule(path.parent, today, retention_days, rescan=True)


def _cutoff(today: date, retention_days: int) -> date:
    # date.min also means no expiry; clamp very large configured durations without timedelta overflow.
    return date.fromordinal(max(1, today.toordinal() - retention_days)) if retention_days else date.min


def _maintenance_candidates(log_dir: Path, today: date, retention_days: int) -> Iterator[tuple[Path, bool]]:
    """Yield regular files needing attention and whether to delete rather than compress them."""
    cutoff = _cutoff(today, retention_days)
    for path in log_dir.iterdir():
        day = _log_date(path)
        remove = bool(_TEMP_LOG.fullmatch(path.name)) or (day is not None and day < cutoff)
        if (remove or (day is not None and day < today and path.suffix == ".jsonl")) and (
            not path.is_symlink() and path.is_file()
        ):
            yield path, remove


def _has_maintenance_work(log_dir: Path, *, today: date, retention_days: int) -> bool:
    with suppress(FileNotFoundError, NotADirectoryError):
        return next(_maintenance_candidates(log_dir, today, retention_days), None) is not None
    return False


def _archive_exists(target: Path) -> bool:
    if target.exists() or target.is_symlink():
        logger.warning("LLM request log archive already exists", path=str(target))
        return True
    return False


def _compress(path: Path) -> bool:
    with _active_lock:
        if path in _active_log_paths:
            return False
    target = path.with_suffix(".jsonl.gz")
    if _archive_exists(target):
        return True
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        return False
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            with (
                path.open("rb") as source,
                gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=tmp) as archive,
            ):
                shutil.copyfileobj(source, archive, length=1024 * 1024)
            tmp.flush()
            os.fsync(tmp.fileno())
        # Check and commit under the same lock that admits in-process writers.
        with _active_lock:
            after = path.stat(follow_symlinks=False)
            if path in _active_log_paths or (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
            ):
                return False
            if not _archive_exists(target):
                tmp_path.replace(target)
                tmp_path = None
                path.unlink(missing_ok=True)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return True


def maintain_request_logs(log_dir: Path, *, today: date, retention_days: int) -> bool:
    """Return whether a maintenance pass finished without contention, active files, or I/O failures."""
    if not log_dir.is_dir():
        return True
    log_dir = log_dir.resolve()
    lock_path = log_dir / ".maintenance.lock"
    if lock_path.is_symlink() or (lock_file := try_exclusive_file_lock(lock_path)) is None:
        return False
    try:
        completed = True
        candidates = _maintenance_candidates(log_dir, today, retention_days)
        # All deletions first (orphans sort before expired logs), then compression oldest first.
        for path, remove in sorted(candidates, key=lambda item: (not item[1], item[0])):
            try:
                if remove:
                    with _active_lock:
                        if path in _active_log_paths:
                            completed = False
                        else:
                            path.unlink(missing_ok=True)
                elif not _compress(path):
                    completed = False
            except OSError:
                logger.warning("Failed to maintain LLM request log file", path=str(path), exc_info=True)
                completed = False
        return completed
    finally:
        release_file_lock(lock_file)


def _run_maintenance(log_dir: Path, state: _MaintenanceState) -> None:
    while True:
        with _maintenance:
            key, state.pending = state.pending, None
        assert key is not None
        today, retention_days = key
        try:
            completed = maintain_request_logs(log_dir, today=today, retention_days=retention_days)
        except Exception:
            logger.exception("Failed to maintain LLM request logs", directory=str(log_dir))
            completed = False
        with _maintenance:
            if state.pending is None:
                if completed:
                    state.last_completed = key
                state.running = False
                _maintenance.notify_all()
                return


def _schedule(log_dir: Path, today: date, retention_days: int, *, rescan: bool = False) -> None:
    key = (today, retention_days)
    try:
        with _maintenance:
            supplied = log_dir.absolute()
            state = _aliases.get(supplied)
            if not rescan and state is not None and not state.running and state.last_completed == key:
                return
            resolved = log_dir.resolve()
            state = _aliases[supplied] = _states.setdefault(resolved, _MaintenanceState())
            if state.running:
                state.pending = key
                return
            if not rescan and state.last_completed == key:
                return
            if not _has_maintenance_work(resolved, today=today, retention_days=retention_days):
                state.last_completed = key
                return
            state.last_completed = None
            state.pending = key
            thread = threading.Thread(
                target=_run_maintenance,
                args=(resolved, state),
                daemon=True,
                name="llm-request-log-maintenance",
            )
            thread.start()
            state.running = True
    except (OSError, RuntimeError):
        logger.warning("Failed to schedule LLM request log maintenance", directory=str(log_dir), exc_info=True)


def schedule_request_log_maintenance(log_dir: Path, *, today: date, retention_days: int) -> None:
    """Check the directory once per day and retention setting, offloading any work to a daemon thread."""
    _schedule(log_dir, today, retention_days)


def wait_for_request_log_maintenance(log_dir: Path | None = None, timeout: float = 10.0) -> bool:
    """Wait until the selected directory (or all directories) has no worker, without polling."""
    resolved = log_dir.resolve() if log_dir is not None else None
    with _maintenance:
        return _maintenance.wait_for(
            lambda: not any(state.running for path, state in _states.items() if resolved is None or path == resolved),
            timeout=timeout,
        )
