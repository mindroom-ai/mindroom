"""Exercise the on-disk schema, atomic ownership and lease transitions."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from mindroom.reminders.models import DeliveryError, ReminderUpdateRequest
from mindroom.reminders.store import RETENTION_MS, QuotaExceededError, ReminderConflictError, ReminderStore
from tests.reminders.conftest import ALICE, BOB, BOT, LEASE_MS, mkdir_group_writable, request_body

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from tests.reminders.conftest import Clock

pytestmark = pytest.mark.asyncio
_DM = "!dm:localhost"


async def test_store_upgrade_and_reopen(
    store: ReminderStore,
    paths: RuntimePaths,
    clock: Clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A v0 database migrates in place on a group-writable mount without changing its permissions."""
    root = store.path.parent
    mode = 0o2770
    mkdir_group_writable(root, mode)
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
        mkdir_group_writable(paths.storage_root, existing_root_mode)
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


async def test_dm_room_ids_without_database_does_not_create_tracking(
    store: ReminderStore,
    paths: RuntimePaths,
) -> None:
    """A fresh read returns no rooms without creating the tracking directory or database."""
    assert await store.dm_room_ids() == set()
    assert not paths.storage_root.exists()
    assert not (paths.storage_root / "tracking").exists()
    assert not store.path.exists()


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
