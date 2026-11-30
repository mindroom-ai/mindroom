"""Prune and archive closed local days without blocking provider dispatch on compression."""

from __future__ import annotations

import errno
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
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = [
    "acquire_active_log_path",
    "maintain_request_logs",
    "next_policy_generation",
    "release_active_log_path",
    "schedule_request_log_maintenance",
    "wait_for_request_log_maintenance",
]

logger = get_logger(__name__)
_DAILY_LOG = re.compile(r"llm-requests-(\d{4}-\d{2}-\d{2})\.jsonl(?:\.gz)?")
_TEMP_LOG = re.compile(r"\.llm-requests-\d{4}-\d{2}-\d{2}\.jsonl\.gz\..+\.tmp")
_active_lock = threading.Lock()
_active_log_paths: dict[Path, int] = {}
_policy_generations = count(1)
_policy_lock = threading.Lock()


@dataclass(slots=True)
class _MaintenanceState:
    retention_days: int | None = None
    policy_generation: int = 0
    last_completed: tuple[date, int] | None = None
    running: tuple[date, int] | None = None
    pending: tuple[date, int] | None = None


_maintenance = threading.Condition()
_states: dict[Path, _MaintenanceState] = {}


def next_policy_generation() -> int:
    """Order provider log policies by construction, not by when a provider next dispatches."""
    with _policy_lock:
        return next(_policy_generations)


def _log_date(path: Path) -> date | None:
    if match := _DAILY_LOG.fullmatch(path.name):
        try:
            return date.fromisoformat(match[1])
        except ValueError:
            pass
    return None


def acquire_active_log_path(canonical_path: Path) -> Path:
    """Claim an already resolved path before the request or response can append to it."""
    with _active_lock:
        _active_log_paths[canonical_path] = _active_log_paths.get(canonical_path, 0) + 1
    return canonical_path


def release_active_log_path(canonical_path: Path, *, today: date, default_retention_days: int | None = None) -> None:
    """Release one claim and queue a closed day's recheck without touching the filesystem."""
    with _active_lock:
        count = _active_log_paths.get(canonical_path, 0)
        if not count:
            logger.warning("No active LLM request log claim to release", path=str(canonical_path))
            return
        if count > 1:
            _active_log_paths[canonical_path] = count - 1
            return
        del _active_log_paths[canonical_path]
    day = _log_date(canonical_path)
    if day is None or day >= today:
        return
    log_dir = canonical_path.parent
    with _maintenance:
        state = _states.setdefault(log_dir, _MaintenanceState())
        days = state.retention_days if state.retention_days is not None else default_retention_days
        if days is not None:
            # A straddling write may have been deferred or created after today's scan.
            _enqueue(log_dir, state, (today, days), rescan=True)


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


def _copy_safe_mode(source_fd: int, tmp_fd: int, before: os.stat_result) -> None:
    """Widen the temp file's owner-only mode only if it won't grant access to new readers."""
    if hasattr(os, "listxattr"):
        # A temporary file may also have inherited an access ACL from the log directory.
        for fd in (source_fd, tmp_fd):
            try:
                if "system.posix_acl_access" in os.listxattr(fd):
                    return
            except OSError as error:
                if error.errno not in {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.ENODATA}:
                    return
    if before.st_gid != os.fstat(tmp_fd).st_gid:
        if not hasattr(os, "fchown"):
            return
        try:
            os.fchown(tmp_fd, -1, before.st_gid)
        except (OSError, NotImplementedError):
            return
    os.chmod(tmp_fd, stat.S_IMODE(before.st_mode))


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
            with path.open("rb") as source:
                with gzip.GzipFile(filename="", mode="wb", compresslevel=1, fileobj=tmp) as archive:
                    shutil.copyfileobj(source, archive, length=1024 * 1024)
                tmp.flush()
                os.fsync(tmp.fileno())
                _copy_safe_mode(source.fileno(), tmp.fileno(), before)
        # Check and commit under the same lock that admits in-process writers.
        with _active_lock:
            after = path.stat(follow_symlinks=False)
            if path in _active_log_paths or (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_ino,
                after.st_size,
                after.st_mtime_ns,
                after.st_ctime_ns,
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


def _run_maintenance(log_dir: Path, state: _MaintenanceState, key: tuple[date, int]) -> None:
    while True:
        today, retention_days = key
        try:
            if _has_maintenance_work(log_dir, today=today, retention_days=retention_days):
                maintain_request_logs(log_dir, today=today, retention_days=retention_days)
        except Exception:
            logger.exception("Failed to maintain LLM request logs", directory=str(log_dir))
        with _maintenance:
            if state.pending is None:
                # Do not retry failures on every request; releases explicitly requeue deferred files.
                state.last_completed = key
                state.running = None
                _maintenance.notify_all()
                return
            key, state.pending = state.pending, None
            state.running = key


def _enqueue(log_dir: Path, state: _MaintenanceState, key: tuple[date, int], *, rescan: bool = False) -> None:
    """Queue work under the scheduler lock, without accessing the directory."""
    if state.running is not None:
        if rescan or state.running != key or state.pending is not None:
            state.pending = key
        return
    if not rescan and state.last_completed == key:
        return
    try:
        threading.Thread(
            target=_run_maintenance,
            args=(log_dir, state, key),
            daemon=True,
            name="llm-request-log-maintenance",
        ).start()
    except RuntimeError:
        logger.warning("Failed to start LLM request log maintenance", directory=str(log_dir), exc_info=True)
    else:
        state.running = key


def schedule_request_log_maintenance(
    log_dir: Path,
    *,
    today: date,
    retention_days: int,
    policy_generation: int | None = None,
) -> None:
    """Record the latest policy for a resolved directory and schedule its check from the writer thread."""
    generation = next_policy_generation() if policy_generation is None else policy_generation
    with _maintenance:
        state = _states.setdefault(log_dir, _MaintenanceState())
        if generation >= state.policy_generation:
            state.policy_generation = generation
            state.retention_days = retention_days
        if state.retention_days is None:
            return
        retention_days = state.retention_days
        key = (today, retention_days)
        if state.running is not None:
            _enqueue(log_dir, state, key)
            return
        if state.last_completed == key:
            return
    # Leave the state unlocked so other writers can publish their policy during the disk scan.
    try:
        has_work = _has_maintenance_work(log_dir, today=today, retention_days=retention_days)
    except OSError:
        logger.warning("Failed to scan LLM request logs", directory=str(log_dir), exc_info=True)
        has_work = False
    with _maintenance:
        if state.retention_days == retention_days:
            if has_work or state.running is not None:
                _enqueue(log_dir, state, key)
            else:
                state.last_completed = key


def wait_for_request_log_maintenance(log_dir: Path | None = None, timeout: float = 10.0) -> bool:
    """Wait until the selected directory (or all directories) has no worker, without polling."""
    resolved = log_dir.resolve() if log_dir is not None else None
    with _maintenance:
        return _maintenance.wait_for(
            lambda: not any(state.running for path, state in _states.items() if resolved is None or path == resolved),
            timeout=timeout,
        )
