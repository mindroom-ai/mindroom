"""SQLite reminders with short, token-fenced transactions off the event loop."""

from __future__ import annotations

import errno
import logging
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import threading
from contextlib import closing, nullcontext, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.reminders.models import DeliveryError, ReminderRecord, due_at_ms, room_id, user_id, utc_now_ms
from mindroom.sqlite_utils import begun, enter_wal

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.constants import RuntimePaths
    from mindroom.reminders.models import PublicStatus, ReminderCreateRequest, ReminderUpdateRequest

__all__ = [
    "RETENTION_MS",
    "QuotaExceededError",
    "ReminderConflictError",
    "ReminderNotFoundError",
    "ReminderStore",
]

_MAX_ATTEMPTS = 12
_LEASE_MS = 120_000
RETENTION_MS = 90 * 86_400_000
_ACTIVE_LIMIT = 100
_BUSY_TIMEOUT_MS = 5_000
_LEGACY_MIGRATION_LOCK = threading.Lock()
_LOGGER = logging.getLogger(__name__)
_CURSOR_PATTERN = re.compile(r"([0-9]{1,15}):([0-9a-f]{32})")
_SCHEMA = (
    """CREATE TABLE reminders (
        reminder_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, room_id TEXT NOT NULL, event_id TEXT NOT NULL,
        thread_root_id TEXT, due_at_ms INTEGER NOT NULL, note TEXT CHECK(length(note) <= 500),
        updated_at_ms INTEGER NOT NULL, next_attempt_at_ms INTEGER NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('pending','delivering','delivered','cancelled','failed')),
        revision INTEGER NOT NULL DEFAULT 1, attempts INTEGER NOT NULL DEFAULT 0,
        lease_owner TEXT, lease_token TEXT, lease_expires_at_ms INTEGER,
        delivery_room_id TEXT, delivery_sender_id TEXT, delivery_device_id TEXT,
        last_error_code TEXT CHECK(length(last_error_code) <= 32)
    )""",
    "CREATE INDEX reminders_by_owner ON reminders (user_id, due_at_ms, reminder_id)",
    """CREATE INDEX reminders_due ON reminders (next_attempt_at_ms, reminder_id)
       WHERE status IN ('pending','delivering')""",
    """CREATE TABLE reminder_dm_rooms (
        sender_user_id TEXT NOT NULL, user_id TEXT NOT NULL, room_id TEXT NOT NULL, updated_at_ms INTEGER NOT NULL,
        PRIMARY KEY (sender_user_id, user_id)
    )""",
)


class QuotaExceededError(ValueError):
    """An owner already has the maximum number of active reminders."""


class ReminderNotFoundError(LookupError):
    """A reminder does not exist in this owner's scope."""


class ReminderConflictError(ValueError):
    """The reminder can no longer be updated or cancelled."""


def _record(row: sqlite3.Row | None) -> ReminderRecord:
    assert row is not None
    return ReminderRecord.model_validate(dict(row))


def _sidecars(path: Path) -> tuple[Path, ...]:
    return tuple(path.with_name(path.name + suffix) for suffix in ("-wal", "-shm", "-journal"))


def _require_regular(mode: int, kind: Literal["path", "sidecar"]) -> None:
    if not stat.S_ISREG(mode):
        msg = f"Reminder database {kind} must be a regular file."
        raise OSError(msg)


def _secure_sidecars(path: Path) -> None:
    for sidecar in _sidecars(path):
        # Another connection may finish and remove the sidecar while we check it.
        with suppress(FileNotFoundError):
            mode = sidecar.lstat().st_mode
            _require_regular(mode, "sidecar")
            if stat.S_IMODE(mode) != 0o600:
                sidecar.chmod(0o600)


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


def _publish_staged_db(staged_db: Path, path: Path) -> bool:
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
    except OSError as exc:
        if exc.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOSYS}:
            raise
        # Fallback for filesystems without hard links; the database is primary-only.
        if _lstat_if_present(path) is not None:
            return False
        staged_db.replace(path)

    with suppress(OSError):
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    return True


# LEGACY_COMPAT: Reminders database in the storage root instead of tracking/.
# Legacy format: Same SQLite schema, with the DB and its journals directly under storage_root.
# Last legacy release: v2026.12.401; the next writer uses tracking/.
# Handling: Recover a private copy on the destination filesystem, then publish and remove the old files.
# Coverage: tests/reminders/test_store.py::test_legacy_wal_migrates
def _migrate_legacy_file(path: Path, legacy_path: Path) -> None:
    if _lstat_if_present(path) is not None or _lstat_if_present(legacy_path) is None:
        return
    with _LEGACY_MIGRATION_LOCK:
        if _lstat_if_present(path) is not None or (legacy := _lstat_if_present(legacy_path)) is None:
            return
        _require_regular(legacy.st_mode, "path")
        sidecars = _sidecars(legacy_path)
        sources = [legacy_path]
        for sidecar in sidecars:
            if (entry := _lstat_if_present(sidecar)) is not None:
                _require_regular(entry.st_mode, "sidecar")
                sources.append(sidecar)

        # tracking/ may be on a different mount. Never take SQLite WAL locks on the legacy filesystem.
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=".reminders-migrate-", dir=path.parent))
        staged_db = staging_dir / path.name
        try:
            try:
                _stage_legacy_db(sources, staged_db)
            except FileNotFoundError:
                if _lstat_if_present(path) is not None:
                    return  # Another process published and cleaned up before we finished copying.
                raise
            if not _publish_staged_db(staged_db, path):
                return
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


def _open(path: Path, legacy_path: Path) -> sqlite3.Connection:
    _migrate_legacy_file(path, legacy_path)
    tracking_dir = path.parent
    if not tracking_dir.is_dir():
        # Apply the private mode to both new directories without changing existing mounts.
        tracking_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tracking_dir.mkdir(mode=0o700, exist_ok=True)
    # Closing a raw fd on an existing database can release another connection's POSIX locks.
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        except FileExistsError:
            pass  # Another opener created the file; validate it below.
        else:
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
        st = os.lstat(path)
    _require_regular(st.st_mode, "path")
    # SQLite uses the database's permissions when creating its journal/WAL sidecars.
    if stat.S_IMODE(st.st_mode) != 0o600:
        path.chmod(0o600)
    _secure_sidecars(path)
    connection = sqlite3.connect(path, isolation_level=None, timeout=_BUSY_TIMEOUT_MS / 1000)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous = FULL")
        if connection.execute("PRAGMA user_version").fetchone()[0] != 1:
            _migrate(connection)
    except BaseException:
        connection.close()
        raise
    return connection


def _migrate(connection: sqlite3.Connection) -> None:
    # SQLite keeps its existing journal mode if WAL isn't supported by the VFS.
    enter_wal(connection, timeout_seconds=_BUSY_TIMEOUT_MS / 1000)
    with begun(connection, write=True):
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version == 1:
            return  # Another opener migrated the file while we waited for the write lock.
        if version != 0:
            msg = "Unsupported reminder database version."
            raise sqlite3.DatabaseError(msg)
        for statement in _SCHEMA:
            connection.execute(statement)
        connection.execute("PRAGMA user_version = 1")


def _parse_cursor(cursor: str) -> tuple[int, str]:
    if not (match := _CURSOR_PATTERN.fullmatch(cursor)):
        msg = "Invalid reminder cursor."
        raise ValueError(msg)
    return int(match[1]), match[2]


class ReminderStore:
    """Use a private database shared by the scheduler, client routes and agent tools."""

    def __init__(self, runtime_paths: RuntimePaths, *, clock: Callable[[], int] = utc_now_ms) -> None:
        self.path = runtime_paths.storage_root / "tracking" / "reminders.sqlite3"
        self._legacy_path = runtime_paths.storage_root / "reminders.sqlite3"
        self.clock = clock

    async def _run[T](self, op: Callable[[sqlite3.Connection], T], *, write: bool = False) -> T:
        def run() -> T:
            with closing(_open(self.path, self._legacy_path)) as db, begun(db, write=True) if write else nullcontext():
                return op(db)

        return await run_blocking_until_complete(run)

    async def create(self, owner: str, body: ReminderCreateRequest) -> ReminderRecord:
        """Create a reminder, counting the owner's active rows in the same write transaction."""
        user_id(owner)

        def insert(db: sqlite3.Connection) -> ReminderRecord:
            now = self.clock()
            due = due_at_ms(body.due_at, now)
            count = db.execute(
                "SELECT count(*) FROM reminders WHERE user_id=? AND status IN ('pending','delivering')",
                (owner,),
            ).fetchone()[0]
            if count >= _ACTIVE_LIMIT:
                msg = "At most 100 active reminders are allowed."
                raise QuotaExceededError(msg)
            return _record(
                db.execute(
                    """INSERT INTO reminders (reminder_id,user_id,room_id,event_id,thread_root_id,note,due_at_ms,
                   next_attempt_at_ms,updated_at_ms,status) VALUES (?,?,?,?,?,?,?,?,?,'pending')
                   RETURNING *""",
                    (
                        uuid4().hex,
                        owner,
                        body.room_id,
                        body.event_id,
                        body.thread_root_id,
                        body.note,
                        due,
                        due,
                        now,
                    ),
                ).fetchone(),
            )

        return await self._run(insert, write=True)

    @staticmethod
    def _owned(db: sqlite3.Connection, owner: str, reminder_id: str) -> ReminderRecord:
        row = db.execute("SELECT * FROM reminders WHERE user_id=? AND reminder_id=?", (owner, reminder_id)).fetchone()
        if row is None:
            msg = "Reminder not found."
            raise ReminderNotFoundError(msg)
        return _record(row)

    async def get(self, owner: str, reminder_id: str) -> ReminderRecord:
        """Read a record only in its owner's scope."""
        return await self._run(lambda db: self._owned(db, owner, reminder_id))

    async def list_paginated(
        self,
        owner: str,
        *,
        status: PublicStatus | None = None,
        room: str | None = None,
        event: str | None = None,
        cursor: str | None = None,
        limit: int = 50,
    ) -> tuple[list[ReminderRecord], str | None]:
        """List a bounded owner page, using the immutable ordering keys of that page's last row as a cursor."""
        after = _parse_cursor(cursor) if cursor is not None else None
        clauses = ["user_id=?"]
        params: list[str | int] = [owner]
        if status == "pending":
            clauses.append("status IN ('pending','delivering')")
        elif status is not None:
            clauses.append("status=?")
            params.append(status)
        if room is not None:
            clauses.append("room_id=?")
            params.append(room)
        if event is not None:
            clauses.append("event_id=?")
            params.append(event)
        if after is not None:
            clauses.append("(due_at_ms,reminder_id) > (?,?)")
            params.extend(after)
        params.append(limit + 1)
        query = f"SELECT * FROM reminders WHERE {' AND '.join(clauses)} ORDER BY due_at_ms,reminder_id LIMIT ?"  # noqa: S608
        rows = await self._run(lambda db: [_record(row) for row in db.execute(query, params)])
        last = rows[limit - 1] if len(rows) > limit else None
        return rows[:limit], None if last is None else f"{last.due_at_ms}:{last.reminder_id}"

    async def update(self, owner: str, reminder_id: str, body: ReminderUpdateRequest) -> ReminderRecord:
        """Update only an unclaimed reminder; a new due time gets a fresh delivery revision."""

        def apply(db: sqlite3.Connection) -> ReminderRecord:
            record = self._owned(db, owner, reminder_id)
            if record.status != "pending":
                msg = "Only pending reminders may be updated."
                raise ReminderConflictError(msg)
            now = self.clock()
            due = due_at_ms(body.due_at, now) if body.due_at is not None else record.due_at_ms
            changed = due != record.due_at_ms
            note = body.note if "note" in body.model_fields_set else record.note
            return _record(
                db.execute(
                    """UPDATE reminders SET note=?, due_at_ms=?, updated_at_ms=?, revision=revision+?,
                   next_attempt_at_ms=?, attempts=?, last_error_code=? WHERE reminder_id=? RETURNING *""",
                    (
                        note,
                        due,
                        now,
                        int(changed),
                        due if changed else record.next_attempt_at_ms,
                        0 if changed else record.attempts,
                        None if changed else record.last_error_code,
                        reminder_id,
                    ),
                ).fetchone(),
            )

        return await self._run(apply, write=True)

    async def cancel(self, owner: str, reminder_id: str) -> None:
        """Cancel a pending or retrying reminder without a lease; repeat cancellations are harmless."""

        def apply(db: sqlite3.Connection) -> None:
            record = self._owned(db, owner, reminder_id)
            if record.status == "cancelled":
                return
            if record.status != "pending" and not (record.status == "delivering" and record.lease_token is None):
                msg = "Only pending reminders or reminders between delivery attempts may be cancelled."
                raise ReminderConflictError(msg)
            db.execute(
                "UPDATE reminders SET status='cancelled', updated_at_ms=? WHERE reminder_id=?",
                (self.clock(), reminder_id),
            )

        await self._run(apply, write=True)

    async def claim_due(self, now_ms: int, lease_owner: str, lease_ms: int = _LEASE_MS) -> ReminderRecord | None:
        """Claim the next eligible row with a fresh token, including claims abandoned by a crashed worker."""

        def claim(db: sqlite3.Connection) -> ReminderRecord | None:
            db.execute(
                """UPDATE reminders SET status='failed',updated_at_ms=?,last_error_code=?,
                   lease_owner=NULL,lease_token=NULL,lease_expires_at_ms=NULL
                   WHERE status='delivering' AND next_attempt_at_ms<=? AND attempts>=?""",
                (now_ms, DeliveryError.LEASE_EXPIRED, now_ms, _MAX_ATTEMPTS),
            )
            expires = now_ms + lease_ms
            row = db.execute(
                """UPDATE reminders SET status='delivering',lease_owner=?,lease_token=?,lease_expires_at_ms=?,
                   next_attempt_at_ms=?,updated_at_ms=?,attempts=attempts+1 WHERE reminder_id=(
                   SELECT reminder_id FROM reminders WHERE status IN ('pending','delivering') AND next_attempt_at_ms<=?
                   ORDER BY next_attempt_at_ms,reminder_id LIMIT 1) RETURNING *""",
                (lease_owner, uuid4().hex, expires, expires, now_ms, now_ms),
            ).fetchone()
            return _record(row) if row is not None else None

        return await self._run(claim, write=True)

    async def next_due_ms(self) -> int | None:
        """Return the next due, retry, or lease-expiry time."""
        return await self._run(
            lambda db: db.execute(
                "SELECT min(next_attempt_at_ms) FROM reminders WHERE status IN ('pending','delivering')",
            ).fetchone()[0],
        )

    async def pin_delivery_attempt(
        self,
        reminder_id: str,
        lease_token: str,
        room: str,
        sender: str,
        device: str,
    ) -> bool:
        """Pin the replay target before the first network send; never replace an existing pin."""
        return await self._run(
            lambda db: bool(
                db.execute(
                    """UPDATE reminders SET delivery_room_id=?,delivery_sender_id=?,delivery_device_id=?
               WHERE reminder_id=? AND lease_token=? AND lease_expires_at_ms>?
               AND (delivery_room_id IS NULL OR (delivery_room_id=? AND delivery_sender_id=? AND delivery_device_id=?))""",
                    (
                        room_id(room),
                        user_id(sender),
                        device,
                        reminder_id,
                        lease_token,
                        self.clock(),
                        room,
                        sender,
                        device,
                    ),
                ).rowcount,
            ),
            write=True,
        )

    async def _settle(
        self,
        reminder_id: str,
        lease_token: str,
        outcome: Literal["delivered", "failed", "retry", "shutdown"],
        *,
        code: DeliveryError | None = None,
        delay_ms: int = 0,
    ) -> bool:
        def settle(db: sqlite3.Connection) -> bool:
            now = self.clock()
            return bool(
                db.execute(
                    """UPDATE reminders SET lease_owner=NULL, lease_token=NULL, lease_expires_at_ms=NULL,
                   updated_at_ms=:now,
                   status=CASE WHEN :outcome IN ('delivered','failed') THEN :outcome
                               WHEN :outcome='retry' AND attempts>=:max_attempts THEN 'failed'
                               WHEN delivery_room_id IS NULL THEN 'pending' ELSE 'delivering' END,
                   next_attempt_at_ms=:next_at,
                   last_error_code=CASE WHEN :outcome='shutdown' THEN last_error_code ELSE :code END,
                   attempts=attempts-(:outcome='shutdown') WHERE reminder_id=:reminder_id AND lease_token=:lease_token""",
                    {
                        "now": now,
                        "outcome": outcome,
                        "max_attempts": _MAX_ATTEMPTS,
                        "next_at": now + delay_ms,
                        "code": code,
                        "reminder_id": reminder_id,
                        "lease_token": lease_token,
                    },
                ).rowcount,
            )

        return await self._run(settle, write=True)

    async def mark_delivered(self, reminder_id: str, lease_token: str) -> bool:
        """Complete an accepted send if the caller still owns its token."""
        return await self._settle(reminder_id, lease_token, "delivered")

    async def mark_retry(self, reminder_id: str, lease_token: str, code: DeliveryError, delay_ms: int) -> bool:
        """Back off or fail at the attempt limit; keep pinned payloads immutable during retry."""
        return await self._settle(reminder_id, lease_token, "retry", code=code, delay_ms=delay_ms)

    async def mark_failed(self, reminder_id: str, lease_token: str, code: DeliveryError) -> bool:
        """Fail a delivery that cannot be safely replayed."""
        return await self._settle(reminder_id, lease_token, "failed", code=code)

    async def release_on_shutdown(self, reminder_id: str, lease_token: str) -> bool:
        """Make work reclaimable now without charging an attempt or dropping a replay pin."""
        return await self._settle(reminder_id, lease_token, "shutdown")

    async def prune_terminal(self, older_than_ms: int) -> int:
        """Remove only terminal rows last changed before the cutoff."""
        return await self._run(
            lambda db: (
                db.execute(
                    "DELETE FROM reminders WHERE status IN ('delivered','cancelled','failed') AND updated_at_ms<?",
                    (older_than_ms,),
                ).rowcount
            ),
            write=True,
        )

    async def dm_room_ids(self) -> set[str]:
        """Read recorded DM room IDs, relocating a legacy database if needed."""

        def read() -> set[str]:
            _migrate_legacy_file(self.path, self._legacy_path)
            if (entry := _lstat_if_present(self.path)) is None:
                return set()
            _require_regular(entry.st_mode, "path")
            # Read-only mode cannot recreate a DB that disappears after the path check.
            uri = f"{self.path.as_uri()}?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT_MS / 1000)) as db:
                return {row[0] for row in db.execute("SELECT DISTINCT room_id FROM reminder_dm_rooms")}

        return await run_blocking_until_complete(read)

    async def dm_room(self, sender: str, owner: str) -> str | None:
        """Get a DM hint, which is not evidence that the room is still private."""
        row = await self._run(
            lambda db: db.execute(
                "SELECT room_id FROM reminder_dm_rooms WHERE sender_user_id=? AND user_id=?",
                (sender, owner),
            ).fetchone(),
        )
        return row[0] if row is not None else None

    async def remember_dm(self, sender: str, owner: str, room: str) -> None:
        """Save the latest DM for this bot and owner."""
        await self._run(
            lambda db: (
                db.execute(
                    """INSERT INTO reminder_dm_rooms VALUES (?,?,?,?) ON CONFLICT(sender_user_id,user_id)
               DO UPDATE SET room_id=excluded.room_id,updated_at_ms=excluded.updated_at_ms""",
                    (user_id(sender), user_id(owner), room_id(room), self.clock()),
                ).rowcount
            ),
            write=True,
        )
