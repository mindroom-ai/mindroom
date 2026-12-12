"""Recover reminder databases left at the root of older installations."""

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

from mindroom import durable_write
from mindroom.orchestration.storage_preparation import prepare_runtime_storage
from mindroom.reminders.legacy_migration import migrate_legacy_reminders_database
from mindroom.reminders.store import ReminderStore
from mindroom.storage_format import CURRENT_STORAGE_FORMAT_VERSION, check_storage_format, finalize_storage_format
from tests.reminders.conftest import ALICE, BOT, mkdir_group_writable, request_body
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
        mkdir_group_writable(store.path.parent, existing_mode)
    connect = Mock(wraps=sqlite3.connect)
    monkeypatch.setattr(sqlite3, "connect", connect)
    sync_directory = Mock(wraps=durable_write.fsync_directory_durable)
    monkeypatch.setattr("mindroom.reminders.legacy_migration.fsync_directory_durable", sync_directory)

    assert migrate_legacy_reminders_database(legacy_path.parent) is True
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
    monkeypatch.setattr("mindroom.reminders.legacy_migration.fsync_directory_durable", sync_directory)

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

    assert migrate_legacy_reminders_database(legacy_path.parent) is False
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


async def test_prepare_runtime_storage_migrates_legacy_wal(
    paths: RuntimePaths,
    legacy_path: Path,
    legacy_reminders: list[ReminderRecord],
) -> None:
    """Recover WAL writes and permit stamping before opening the runtime's reminder store."""
    destination = paths.storage_root / "tracking" / "reminders.sqlite3"
    initial = check_storage_format(paths)
    assert not destination.exists()

    blockers = await prepare_runtime_storage(paths)

    assert blockers == ()
    assert destination.is_file()
    assert not legacy_path.exists()
    # Read only the main database: the WAL's rows must already be checkpointed.
    with closing(sqlite3.connect(f"{destination.as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        assert db.execute("SELECT reminder_id, note FROM reminders ORDER BY due_at_ms").fetchall() == [
            (reminder.reminder_id, reminder.note) for reminder in legacy_reminders
        ]
        assert db.execute("SELECT room_id FROM reminder_dm_rooms").fetchall() == [(_DM,)]

    (volume,) = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
    assert volume.format_version == CURRENT_STORAGE_FORMAT_VERSION
    assert volume.stamp_path.is_file()


async def test_prepare_runtime_storage_withholds_stamp_for_corrupt_legacy_database(
    paths: RuntimePaths,
    legacy_path: Path,
) -> None:
    """Leave corrupt optional reminder storage in place without certifying the volume."""
    legacy_path.parent.mkdir(parents=True)
    corrupt = b"not a SQLite database"
    legacy_path.write_bytes(corrupt)
    initial = check_storage_format(paths)

    blockers = await prepare_runtime_storage(paths)

    assert blockers == ("reminders: DatabaseError",)
    (volume,) = finalize_storage_format(paths, blockers=blockers, initial_statuses=initial)
    assert not volume.stamp_path.exists()
    assert not (paths.storage_root / "tracking" / "reminders.sqlite3").exists()
    assert legacy_path.read_bytes() == corrupt
