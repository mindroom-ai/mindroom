"""Relocate the legacy reminders database and recover its committed WAL writes.

Startup tries the move, and opening the reminder store can retry it.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import tempfile
import threading
from contextlib import closing, suppress
from pathlib import Path
from typing import Literal

from mindroom.durable_write import fsync_directory_durable
from mindroom.logging_config import get_logger

__all__ = ["migrate_legacy_reminders_database"]

_BUSY_TIMEOUT_MS = 5_000
_LEGACY_MIGRATION_LOCK = threading.Lock()
_LOGGER = get_logger(__name__)


def _sidecars(path: Path) -> tuple[Path, ...]:
    return tuple(path.with_name(path.name + suffix) for suffix in ("-wal", "-shm", "-journal"))


def _require_regular(mode: int, kind: Literal["path", "sidecar"]) -> None:
    if not stat.S_ISREG(mode):
        msg = f"Reminder database {kind} must be a regular file."
        raise OSError(msg)


def _lstat_if_present(path: Path) -> os.stat_result | None:
    with suppress(FileNotFoundError):
        return os.lstat(path)
    return None


def _stage_legacy_db(sources: list[Path], staged_db: Path) -> None:
    for source in sources:
        if source.name.endswith("-shm"):  # SQLite rebuilds the WAL index locally.
            continue
        staged = staged_db.with_name(source.name)
        shutil.copyfile(source, staged)
        staged.chmod(0o600)
    with closing(sqlite3.connect(staged_db, isolation_level=None, timeout=_BUSY_TIMEOUT_MS / 1000)) as db:
        busy, log, checkpointed = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        if busy != 0 or (log > 0 and checkpointed < log):
            msg = "Could not checkpoint the legacy reminder database."
            raise sqlite3.OperationalError(msg)
        # A successful checkpoint does not verify pages outside the WAL.
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            msg = "Legacy reminder database failed its integrity check."
            raise sqlite3.DatabaseError(msg)
    with staged_db.open("r+b") as db_file:
        os.fchmod(db_file.fileno(), 0o600)
        os.fsync(db_file.fileno())


def _publish_staged_db(staged_db: Path, path: Path, *, created_tracking_dir: bool) -> bool:
    # SQLite could replay a leftover journal against the newly published database.
    for sidecar in _sidecars(path):
        if _lstat_if_present(sidecar) is not None:
            if _lstat_if_present(path) is not None:
                return False  # Another process already published and opened the database.
            msg = f"Cannot migrate the reminder database: orphaned destination sidecar {sidecar.name} exists."
            raise OSError(msg)
    try:
        os.link(staged_db, path)
    except FileExistsError:
        return False
    fsync_directory_durable(path.parent)
    if created_tracking_dir:
        fsync_directory_durable(path.parent.parent)
    return True


# LEGACY_COMPAT: Reminders database in the storage root instead of tracking/.
# Legacy format: Same SQLite schema, with the DB and its journals directly under storage_root.
# Last legacy release: v2026.12.401; the next writer uses tracking/.
# Handling: Recover a private copy on the destination filesystem, then publish and remove the old files.
# Coverage: tests/reminders/test_legacy_migration.py::test_legacy_wal_migrates
def migrate_legacy_reminders_database(storage_root: Path) -> bool:
    """Move the legacy database to tracking/, returning whether this call published it."""
    legacy_path = storage_root / "reminders.sqlite3"
    path = storage_root / "tracking" / legacy_path.name
    if _lstat_if_present(path) is not None or _lstat_if_present(legacy_path) is None:
        return False
    with _LEGACY_MIGRATION_LOCK:
        if _lstat_if_present(path) is not None or (legacy := _lstat_if_present(legacy_path)) is None:
            return False
        _require_regular(legacy.st_mode, "path")
        sidecars = _sidecars(legacy_path)
        sources = [legacy_path]
        for sidecar in sidecars:
            if (entry := _lstat_if_present(sidecar)) is not None:
                _require_regular(entry.st_mode, "sidecar")
                sources.append(sidecar)

        # tracking/ may be on a different mount. Never take SQLite WAL locks on the legacy filesystem.
        created_tracking_dir = _lstat_if_present(path.parent) is None
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=".reminders-migrate-", dir=path.parent))
        staged_db = staging_dir / path.name
        try:
            try:
                _stage_legacy_db(sources, staged_db)
            except FileNotFoundError:
                if _lstat_if_present(path) is not None:
                    return False  # Another process published and cleaned up before we finished copying.
                raise
            if not _publish_staged_db(staged_db, path, created_tracking_dir=created_tracking_dir):
                return False
            for source in (legacy_path, *sidecars):
                try:
                    source.unlink(missing_ok=True)
                except OSError:
                    _LOGGER.warning(
                        "Could not remove legacy reminder database file %s after migration.",
                        source.name,
                        exc_info=True,
                    )
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
        return True
