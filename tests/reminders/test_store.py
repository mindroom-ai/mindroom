"""Exercise the on-disk schema, atomic ownership and lease transitions."""

from __future__ import annotations

import asyncio
import errno
import os
import shutil
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

import pytest
import pytest_asyncio
from pydantic import ValidationError

from mindroom import durable_write
from mindroom.reminders.models import DeliveryError, ReminderUpdateRequest
from mindroom.reminders.store import RETENTION_MS, QuotaExceededError, ReminderConflictError, ReminderStore
from tests.reminders.conftest import ALICE, BOB, BOT, LEASE_MS, request_body
from tests.runtime_fixture_helpers import test_runtime_paths as make_paths

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.reminders.models import ReminderRecord
    from tests.reminders.conftest import Clock

pytestmark = pytest.mark.asyncio
_DM = "!dm:localhost"


@pytest.fixture
def legacy_path(paths: RuntimePaths) -> Path:
    """Address the pre-tracking database location."""
    return paths.storage_root / "reminders.sqlite3"


def _mkdir_group_writable(path: Path, mode: int) -> None:
    path.mkdir(parents=True)
    # A filesystem may strip setgid if the test process is not in the inherited group.
    os.chown(path, -1, os.getegid())
    path.chmod(mode)


@pytest_asyncio.fixture(loop_scope="function")
async def legacy_reminders(tmp_path: Path, legacy_path: Path, clock: Clock) -> list[ReminderRecord]:
    """Snapshot a DB with one checkpointed reminder and committed writes still in WAL."""
    seed = ReminderStore(make_paths(tmp_path / "seed"), clock=clock)
    first = await seed.create(ALICE, request_body(clock, note="Checkpointed"))
    with closing(sqlite3.connect(seed.path)) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT count(*) FROM reminders").fetchone() == (1,)
        second = await seed.create(ALICE, request_body(clock, due_at=clock.at(1000), note="In WAL"))
        await seed.remember_dm(BOT, ALICE, _DM)
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal", "-shm"):
            shutil.copyfile(f"{seed.path}{suffix}", f"{legacy_path}{suffix}")
    legacy_path.chmod(0o644)
    return [first, second]


async def test_store_upgrade_and_reopen(
    store: ReminderStore,
    paths: RuntimePaths,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A v0 database migrates in place on a group-writable mount without changing its permissions."""
    root = store.path.parent
    mode = 0o2770
    _mkdir_group_writable(root, mode)
    store.path.touch(mode=0o644)

    chmod = Path.chmod

    def chmod_as_unprivileged(path: Path, new_mode: int, *, follow_symlinks: bool = True) -> None:
        if path == root:
            raise PermissionError
        chmod(path, new_mode, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "chmod", chmod_as_unprivileged)
    record = await store.create(ALICE, request_body(clock, note="My own note"))
    assert stat.S_IMODE(root.stat().st_mode) == mode
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone() == (1,)
        assert connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")} == {
            "reminders",
            "reminder_dm_rooms",
        }
        for suffix in ("-wal", "-shm"):
            sidecar = store.path.with_name(store.path.name + suffix)
            assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
    reopened = ReminderStore(paths, clock=clock)
    assert await reopened.get(ALICE, record.reminder_id) == record
    with closing(sqlite3.connect(store.path)) as connection:
        connection.execute("PRAGMA user_version = 2")
    with pytest.raises(sqlite3.DatabaseError, match="Unsupported"):
        await reopened.create(ALICE, request_body(clock))


@pytest.mark.parametrize("existing_root_mode", [None, 0o770], ids=["fresh-root", "existing-root"])
async def test_new_storage_is_private(
    store: ReminderStore,
    paths: RuntimePaths,
    clock: Clock,
    existing_root_mode: int | None,
) -> None:
    """Create private storage without changing an existing storage root's mode."""
    assert store.path == paths.storage_root / "tracking" / "reminders.sqlite3"
    if existing_root_mode is None:
        assert not paths.storage_root.exists()
    else:
        _mkdir_group_writable(paths.storage_root, existing_root_mode)
    assert not store.path.parent.exists()
    previous_umask = os.umask(0o022)
    try:
        await store.create(ALICE, request_body(clock))
    finally:
        os.umask(previous_umask)
    assert stat.S_IMODE(paths.storage_root.stat().st_mode) == (existing_root_mode or 0o700)
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    with closing(sqlite3.connect(store.path)) as connection:
        assert connection.execute("SELECT count(*) FROM reminders").fetchone() == (1,)
        for suffix in ("-wal", "-shm"):
            assert stat.S_IMODE(Path(f"{store.path}{suffix}").stat().st_mode) == 0o600


@pytest.mark.parametrize(
    "existing_mode",
    [None, 0o2770],
    ids=["fresh-tracking", "existing-tracking"],
)
async def test_legacy_wal_migrates(
    store: ReminderStore,
    legacy_path: Path,
    legacy_reminders: list[ReminderRecord],
    existing_mode: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recover committed WAL records on the tracking filesystem, never on the legacy filesystem."""
    if existing_mode is not None:
        _mkdir_group_writable(store.path.parent, existing_mode)
    connect = Mock(wraps=sqlite3.connect)
    monkeypatch.setattr(sqlite3, "connect", connect)
    sync_directory = Mock(wraps=durable_write.fsync_directory_durable)
    monkeypatch.setattr("mindroom.reminders.store.fsync_directory_durable", sync_directory)

    assert await store.list_paginated(ALICE) == (legacy_reminders, None)
    assert await store.dm_room(BOT, ALICE) == _DM
    assert all(Path(connect_call.args[0]).is_relative_to(store.path.parent) for connect_call in connect.call_args_list)
    expected_syncs = [call(store.path.parent)]
    if existing_mode is None:
        expected_syncs.append(call(legacy_path.parent))
    assert sync_directory.call_args_list == expected_syncs
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.path.parent.stat().st_mode) == (existing_mode or 0o700)
    assert not list(legacy_path.parent.glob(f"{legacy_path.name}*"))
    assert not list(store.path.parent.glob(".reminders-migrate-*"))


@pytest.mark.usefixtures("legacy_reminders")
async def test_legacy_migration_requires_hard_links(
    store: ReminderStore,
    legacy_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave the legacy database intact if atomic publication is unavailable."""
    original_files = {path: path.read_bytes() for path in (legacy_path, Path(f"{legacy_path}-wal"))}
    monkeypatch.setattr(os, "link", Mock(side_effect=OSError(errno.EOPNOTSUPP, "hard links unsupported")))

    with pytest.raises(OSError, match="hard links unsupported"):
        await store.list_paginated(ALICE)
    assert not store.path.exists()
    for path, contents in original_files.items():
        assert path.read_bytes() == contents


async def test_legacy_migration_preserves_source_on_directory_sync_failure(
    store: ReminderStore,
    legacy_path: Path,
    legacy_reminders: list[ReminderRecord],
    paths: RuntimePaths,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If publication durability is unconfirmed, keep the source even across a reopen."""
    original_files = {path: path.read_bytes() for path in (legacy_path, Path(f"{legacy_path}-wal"))}
    sync_directory = Mock(side_effect=OSError(errno.EIO, "dir sync failed"))
    monkeypatch.setattr("mindroom.reminders.store.fsync_directory_durable", sync_directory)

    with pytest.raises(OSError, match="dir sync failed"):
        await store.list_paginated(ALICE)
    assert store.path.is_file()
    for path, contents in original_files.items():
        assert path.read_bytes() == contents

    reopened = ReminderStore(paths, clock=clock)
    assert await reopened.list_paginated(ALICE) == (legacy_reminders, None)
    for path, contents in original_files.items():
        assert path.read_bytes() == contents


async def test_existing_tracking_database_wins(store: ReminderStore, clock: Clock, legacy_path: Path) -> None:
    """Do not open or delete the legacy file when the tracking database exists."""
    record = await store.create(ALICE, request_body(clock))
    legacy_path.write_bytes(b"untouched legacy file")

    assert await store.get(ALICE, record.reminder_id) == record
    assert legacy_path.read_bytes() == b"untouched legacy file"


@pytest.mark.usefixtures("legacy_reminders")
async def test_legacy_migration_rejects_an_orphaned_destination_wal(
    store: ReminderStore,
    legacy_path: Path,
    tmp_path: Path,
    clock: Clock,
) -> None:
    """Do not replay a stale destination WAL against the migrated database."""
    stale = ReminderStore(make_paths(tmp_path / "stale"), clock=clock)
    await stale.remember_dm(BOT, ALICE, _DM)
    orphan = Path(f"{store.path}-wal")
    orphan.parent.mkdir()
    with closing(sqlite3.connect(stale.path)) as reader:
        reader.execute("BEGIN")
        assert reader.execute("SELECT room_id FROM reminder_dm_rooms").fetchone() == (_DM,)
        await stale.remember_dm(BOT, ALICE, "!unrelated:localhost")
        shutil.copyfile(f"{stale.path}-wal", orphan)
    original_files = {path: path.read_bytes() for path in (orphan, *legacy_path.parent.glob(f"{legacy_path.name}*"))}

    with pytest.raises(OSError, match="orphaned destination sidecar"):
        await store.dm_room_ids()
    for path, contents in original_files.items():
        assert path.read_bytes() == contents
    assert not store.path.exists()
    assert not list(store.path.parent.glob(".reminders-migrate-*"))


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
@pytest.mark.parametrize("kind", ["symlink", "directory"])
async def test_legacy_paths_must_be_regular_files(
    store: ReminderStore,
    legacy_path: Path,
    suffix: str,
    kind: str,
) -> None:
    """Reject unsafe legacy files, even the SHM file that is not copied."""
    legacy_path.parent.mkdir(parents=True)
    if suffix:
        legacy_path.touch()
    path = Path(f"{legacy_path}{suffix}")
    if kind == "symlink":
        path.symlink_to(path.with_name("missing.sqlite3"))
    else:
        path.mkdir()

    kind_name = "sidecar" if suffix else "path"
    with pytest.raises(OSError, match=f"Reminder database {kind_name} must be a regular file"):
        await store.list_paginated(ALICE)
    assert not store.path.exists()


async def test_corrupt_legacy_database_is_not_published(store: ReminderStore, legacy_path: Path) -> None:
    """Do not delete the source or leave a staged copy if SQLite cannot read it."""
    legacy_path.parent.mkdir(parents=True)
    legacy_path.write_bytes(b"not a SQLite database")

    with pytest.raises(sqlite3.DatabaseError):
        await store.list_paginated(ALICE)
    assert legacy_path.read_bytes() == b"not a SQLite database"
    assert not store.path.exists()
    assert not list(store.path.parent.glob(".reminders-migrate-*"))


async def test_legacy_database_with_damaged_table_page_is_not_published(
    store: ReminderStore,
    legacy_path: Path,
    clock: Clock,
    tmp_path: Path,
) -> None:
    """A readable schema and recoverable WAL do not mean all table pages are intact."""
    seed = ReminderStore(make_paths(tmp_path / "seed"), clock=clock)
    await seed.create(ALICE, request_body(clock))
    legacy_path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(seed.path)) as connection:
        page_size = connection.execute("PRAGMA page_size").fetchone()[0]
        root_page = connection.execute("SELECT rootpage FROM sqlite_schema WHERE name = 'reminders'").fetchone()[0]
        # Leave committed DM data in the WAL without replacing the reminders table page.
        await seed.remember_dm(BOT, ALICE, _DM)
        for suffix in ("", "-wal", "-shm"):
            shutil.copyfile(f"{seed.path}{suffix}", f"{legacy_path}{suffix}")
    with legacy_path.open("r+b") as db_file:
        db_file.seek((root_page - 1) * page_size)
        db_file.write(b"\x00")  # Invalidate the table's B-tree page type.
    original_files = {path: path.read_bytes() for path in legacy_path.parent.glob(f"{legacy_path.name}*")}

    with pytest.raises(sqlite3.DatabaseError):
        await store.dm_room_ids()
    for path, contents in original_files.items():
        assert path.read_bytes() == contents
    assert not store.path.exists()
    assert not list(store.path.parent.glob(".reminders-migrate-*"))


async def test_dm_room_ids_without_database_does_not_create_tracking(
    store: ReminderStore,
    paths: RuntimePaths,
) -> None:
    """A fresh read returns no rooms without creating the tracking directory or database."""
    assert await store.dm_room_ids() == set()
    assert not paths.storage_root.exists()
    assert not (paths.storage_root / "tracking").exists()
    assert not store.path.exists()


@pytest.mark.usefixtures("legacy_reminders")
async def test_dm_room_ids_reads_migrated_database(store: ReminderStore, legacy_path: Path) -> None:
    """Room exclusions are available even before the first writable store open."""
    assert await store.dm_room_ids() == {_DM}
    assert store.path.exists()
    assert not legacy_path.exists()


async def test_concurrent_stores_migrate_once(
    paths: RuntimePaths,
    clock: Clock,
    store: ReminderStore,
    legacy_path: Path,
    legacy_reminders: list[ReminderRecord],
) -> None:
    """Competing first writers preserve both migrated and newly created reminders."""
    stores = [ReminderStore(paths, clock=clock) for _ in range(8)]
    new = await asyncio.gather(*(opener.create(ALICE, request_body(clock)) for opener in stores))
    records, _ = await store.list_paginated(ALICE)
    assert {row.reminder_id for row in records} == {row.reminder_id for row in legacy_reminders + new}
    assert await store.dm_room_ids() == {_DM}
    assert not legacy_path.exists()


async def test_existing_database_is_secured_without_raw_open(
    store: ReminderStore,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tighten permissions without opening a raw descriptor that could drop SQLite locks."""
    reminder = await store.create(ALICE, request_body(clock))
    store.path.chmod(0o644)
    raw_open = Mock(wraps=os.open)
    monkeypatch.setattr(os, "open", raw_open)

    assert await store.get(ALICE, reminder.reminder_id) == reminder
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    assert not any(call.args[0] == store.path for call in raw_open.call_args_list)


async def test_reopen_tightens_an_existing_wal_without_discarding_it(
    store: ReminderStore,
    paths: RuntimePaths,
    clock: Clock,
) -> None:
    """An existing WAL may contain committed data not yet checkpointed into the database."""
    reminder = await store.create(ALICE, request_body(clock))
    wal = store.path.with_name(store.path.name + "-wal")
    with closing(sqlite3.connect(store.path)) as connection:
        connection.execute("UPDATE reminders SET note = ?", ("Committed in WAL",))
        connection.commit()
        wal.chmod(0o644)
        inode = wal.stat().st_ino

        reopened = ReminderStore(paths, clock=clock)
        assert (await reopened.get(ALICE, reminder.reminder_id)).note == "Committed in WAL"
        assert wal.stat().st_ino == inode
        assert stat.S_IMODE(wal.stat().st_mode) == 0o600


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
@pytest.mark.parametrize("kind", ["symlink", "directory"])
async def test_database_sidecars_must_be_regular_files(
    store: ReminderStore,
    clock: Clock,
    suffix: str,
    kind: str,
) -> None:
    """Reject unsafe sidecar types before giving their paths to SQLite."""
    reminder = await store.create(ALICE, request_body(clock))
    sidecar = store.path.with_name(store.path.name + suffix)
    if kind == "symlink":
        sidecar.symlink_to(store.path)
    else:
        sidecar.mkdir()

    with pytest.raises(OSError, match="Reminder database sidecar must be a regular file"):
        await store.get(ALICE, reminder.reminder_id)


async def test_database_path_rejects_symlink(store: ReminderStore, clock: Clock) -> None:
    """Do not open a database through a symlink, even to a regular file."""
    store.path.parent.mkdir(parents=True)
    target = store.path.with_name("other.sqlite3")
    target.touch()
    store.path.symlink_to(target)

    with pytest.raises(OSError, match="Reminder database path must be a regular file"):
        await store.create(ALICE, request_body(clock))


async def test_active_quota_is_atomic_across_connections(store: ReminderStore, clock: Clock) -> None:
    """Concurrent creation may not exceed the owner cap, even when one reminder is delivering."""
    first = await store.create(ALICE, request_body(clock))
    claimed = await store.claim_due(clock(), "worker")
    assert claimed is not None
    assert claimed.reminder_id == first.reminder_id
    results = await asyncio.gather(
        *(store.create(ALICE, request_body(clock)) for _ in range(108)),
        return_exceptions=True,
    )
    denied = [result for result in results if isinstance(result, BaseException)]
    assert len(denied) == 9
    assert all(isinstance(error, QuotaExceededError) for error in denied)
    assert len((await store.list_paginated(ALICE, status="pending", limit=100))[0]) == 100
    assert (await store.create(BOB, request_body(clock))).user_id == BOB
    alice_rows, _ = await store.list_paginated(ALICE, limit=100)
    await store.cancel(ALICE, next(row.reminder_id for row in alice_rows if row.status == "pending"))
    assert (await store.create(ALICE, request_body(clock))).status == "pending"


@pytest.mark.parametrize(
    "fields",
    [
        {"room_id": "#alias:localhost"},
        {"room_id": "!missing-server"},
        {"room_id": "!room:evil/host"},
        {"room_id": "!room:bad..labels"},
        {"room_id": "!room:example.org:65536"},
        {"room_id": "!room:2001:db8::1"},
        {"room_id": "!room:[2001:::1]:8448"},
        {"room_id": "!room:[fe80::1%eth0]"},
        {"event_id": "event"},
        {"event_id": "$"},
        {"event_id": "$event with spaces"},
        {"thread_root_id": "!room"},
        {"due_at": "2030-01-01T00:00:00"},
        {"due_at": 1893456000},
        {"note": "x" * 501},
        {"note": 12},
        {"body": "E2EE source plaintext"},
        {"sender_display_name": "Source sender"},
    ],
)
async def test_invalid_requests_never_reach_disk(store: ReminderStore, clock: Clock, fields: dict[str, object]) -> None:
    """Invalid Matrix IDs, naive dates, oversized notes and source-content fields are refused."""
    with pytest.raises(ValidationError):
        await store.create(ALICE, request_body(clock, **fields))
    assert not store.path.exists()


@pytest.mark.parametrize("server", ["example.org:8448", "[2001:db8::1]", "[::ffff:192.0.2.1]:65535"])
async def test_accepts_server_qualified_ids(store: ReminderStore, clock: Clock, server: str) -> None:
    """The reminder boundary accepts both DNS names and bracketed IPv6 with optional ports."""
    room = f"!room:{server}"
    event = f"$event:{server}"
    record = await store.create(f"@owner:{server}", request_body(clock, room_id=room, event_id=event))
    assert (record.room_id, record.event_id) == (room, event)


async def test_due_grace_utc_normalization_and_note_presence(store: ReminderStore, clock: Clock) -> None:
    """A grace-period reminder can fire now; rescheduling changes its revision, but omission does not clear its note."""
    with pytest.raises(ValueError, match="60 seconds"):
        await store.create(ALICE, request_body(clock, due_at=clock.at(-60_001)))
    with pytest.raises(ValueError, match="Matrix ID"):
        await store.create("@invalid user:localhost", request_body(clock))
    record = await store.create(ALICE, request_body(clock, due_at=clock.at(-60_000), note="user note"))
    assert await store.next_due_ms() == clock() - 60_000
    assert (await store.list_paginated(ALICE, status="pending"))[0] == [record]
    changed = await store.update(
        ALICE,
        record.reminder_id,
        ReminderUpdateRequest.model_validate({"due_at": "2030-01-01T02:30:00+02:00"}),
    )
    assert changed.public().due_at == clock.at(1_800_000)
    assert changed.revision == record.revision + 1
    assert changed.note == "user note"
    assert await store.claim_due(clock(), "worker") is None
    cleared = await store.update(ALICE, record.reminder_id, ReminderUpdateRequest(note=None))
    assert cleared.note is None
    assert cleared.revision == changed.revision
    with pytest.raises(ValidationError, match="due_at"):
        ReminderUpdateRequest.model_validate({"due_at": None})


async def test_expired_claim_fences_every_old_settlement(store: ReminderStore, clock: Clock) -> None:
    """One claimant wins, the expired claim keeps its pin, and the old worker can no longer mutate it."""
    record = await store.create(ALICE, request_body(clock))
    claims = await asyncio.gather(*(store.claim_due(clock(), f"worker{n}") for n in range(6)))
    [old] = [item for item in claims if item is not None]
    assert old.lease_token is not None
    assert old.attempts == 1
    assert old.lease_expires_at_ms == clock() + LEASE_MS
    assert await store.pin_delivery_attempt(record.reminder_id, old.lease_token, _DM, BOT, "DEVICE")
    clock.now += LEASE_MS - 1
    assert await store.claim_due(clock(), "worker-new") is None
    clock.now += 1
    assert not await store.pin_delivery_attempt(record.reminder_id, old.lease_token, _DM, BOT, "DEVICE")
    new = await store.claim_due(clock(), "worker-new")
    assert new is not None
    assert new.lease_token != old.lease_token
    assert new.lease_token is not None
    assert new.attempts == 2
    assert new.delivery_room_id == _DM
    assert not await store.pin_delivery_attempt(record.reminder_id, new.lease_token, _DM, BOT, "NEWDEVICE")
    assert not await store.mark_delivered(record.reminder_id, old.lease_token)
    assert not await store.mark_retry(record.reminder_id, old.lease_token, DeliveryError.SEND_FAILED, 1)
    assert not await store.mark_failed(record.reminder_id, old.lease_token, DeliveryError.REPLAY_UNSAFE)
    assert not await store.release_on_shutdown(record.reminder_id, old.lease_token)
    with pytest.raises(ReminderConflictError):
        await store.cancel(ALICE, record.reminder_id)
    assert await store.mark_delivered(record.reminder_id, new.lease_token)
    assert (await store.get(ALICE, record.reminder_id)).status == "delivered"


async def test_cancel_pinned_reminder_only_between_attempts(store: ReminderStore, clock: Clock) -> None:
    """Only cancellation is allowed during pinned backoff, releasing quota and preventing another claim."""
    record = await store.create(ALICE, request_body(clock))
    future = request_body(clock, due_at=clock.at(60_000))
    for _ in range(99):
        await store.create(ALICE, future)
    claim = await store.claim_due(clock(), "worker")
    assert claim is not None
    assert claim.reminder_id == record.reminder_id
    assert claim.lease_token is not None
    assert await store.pin_delivery_attempt(record.reminder_id, claim.lease_token, _DM, BOT, "DEVICE")

    edit = ReminderUpdateRequest(note="new note")
    with pytest.raises(ReminderConflictError):
        await store.update(ALICE, record.reminder_id, edit)
    with pytest.raises(ReminderConflictError):
        await store.cancel(ALICE, record.reminder_id)

    assert await store.mark_retry(record.reminder_id, claim.lease_token, DeliveryError.SEND_FAILED, 5_000)
    retry = await store.get(ALICE, record.reminder_id)
    assert retry.status == "delivering"
    assert retry.delivery_room_id == _DM
    assert retry.lease_token is None
    with pytest.raises(ReminderConflictError):
        await store.update(ALICE, record.reminder_id, edit)
    with pytest.raises(QuotaExceededError):
        await store.create(ALICE, future)

    await store.cancel(ALICE, record.reminder_id)
    assert (await store.get(ALICE, record.reminder_id)).status == "cancelled"
    assert (await store.create(ALICE, future)).status == "pending"
    clock.now = retry.next_attempt_at_ms
    assert await store.claim_due(clock(), "worker") is None


async def test_pruning_respects_retention_and_ignores_active(store: ReminderStore, clock: Clock) -> None:
    """A terminal reminder is retained for 90 days after it became terminal, not after its due time."""
    record = await store.create(ALICE, request_body(clock))
    pending = await store.create(ALICE, request_body(clock))
    await store.cancel(ALICE, record.reminder_id)
    clock.now += RETENTION_MS
    assert await store.prune_terminal(clock() - RETENTION_MS) == 0
    clock.now += 1
    assert await store.prune_terminal(clock() - RETENTION_MS) == 1
    assert (await store.list_paginated(ALICE))[0] == [pending]
