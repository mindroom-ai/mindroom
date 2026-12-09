"""Records the primary trusts leave the state roots that sandbox runners write, once."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING

import pytest
from structlog.testing import capture_logs

from mindroom.agent_modes import resolve_agent_mode
from mindroom.constants import resolve_runtime_paths
from mindroom.legacy_state_root_records import migrate_state_root_records
from mindroom.matrix.invited_rooms_store import (
    invited_rooms_path,
    load_invited_rooms,
    load_pending_room_invites,
    pending_room_invites_path,
)
from mindroom.matrix.personal_room_store import (
    PersonalRoomRecord,
    personal_room_digest,
    personal_room_record_path,
    read_personal_room,
)
from mindroom.orchestration import storage_preparation
from mindroom.orchestration.agent_state_migration import agent_state_migration_complete
from mindroom.orchestrator import main
from mindroom.path_confinement import read_regular_file_within_root
from mindroom.storage_format import StorageFormatError, finalize_storage_format

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths

_ALICE = "@alice:example.org"
_MODE_KEY = json.dumps(["helper", "session"], separators=(",", ":"))


class _MigrationRanError(Exception):
    pass


def _runtime(tmp_path: Path) -> RuntimePaths:
    return resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _mode_choices() -> str:
    record = {"agent": "helper", "session": "session", "mode": "minimal", "set_by": _ALICE, "set_at": "2026-10-01"}
    return json.dumps({_MODE_KEY: record})


@pytest.mark.asyncio
async def test_startup_moves_valid_records_once(tmp_path: Path) -> None:
    """Every kind of record reaches its primary-only path, and later starts never read the old paths again."""
    paths = _runtime(tmp_path)
    storage = paths.storage_root
    record = PersonalRoomRecord(user_id=_ALICE, alias="#personal:example.org", source_room_id="!lobby:example.org")
    old_personal_room = storage / "agents" / "helper" / "personal_rooms" / f"{personal_room_digest(_ALICE)}.json"
    _write(storage / "agents" / "router" / "invited_rooms.json", '["!invited:example.org"]')
    _write(storage / "agents" / "helper" / "pending_room_invites.json", json.dumps({"!pending:example.org": _ALICE}))
    _write(storage / "agents" / "helper" / "agent_modes.json", _mode_choices())
    _write(storage / "private_instances" / "scope" / "helper" / "agent_modes.json", _mode_choices())
    _write(old_personal_room, record.model_dump_json())

    await migrate_state_root_records(paths)

    assert load_invited_rooms(invited_rooms_path(paths, "router")) == {"!invited:example.org"}
    assert load_pending_room_invites(pending_room_invites_path(paths, "helper")) == {"!pending:example.org": _ALICE}
    for state_root in (storage / "agents" / "helper", storage / "private_instances" / "scope" / "helper"):
        assert resolve_agent_mode(paths, state_root, "helper", "session") == "minimal"
    assert read_personal_room(personal_room_record_path(paths, "helper", _ALICE)) == record
    assert not [path for path in (storage / "agents").rglob("*") if path.is_file()]
    assert not [path for path in (storage / "private_instances").rglob("*") if path.is_file()]

    _write(storage / "agents" / "router" / "invited_rooms.json", '["!planted:example.org"]')
    await migrate_state_root_records(paths)

    assert load_invited_rooms(invited_rooms_path(paths, "router")) == {"!invited:example.org"}


@pytest.mark.asyncio
async def test_planted_entries_stay_behind_without_stopping_startup(tmp_path: Path) -> None:
    """Junk, links, FIFOs, misbound records, and records their reader cannot decode stay where workers put them."""
    paths = _runtime(tmp_path)
    agent = paths.storage_root / "agents" / "helper"
    _write(agent / "invited_rooms.json", "{}")
    # The invited-room reader decodes strictly as UTF-8, so it would reject a BOM that json.loads on bytes accepts.
    bom_ledger = paths.storage_root / "agents" / "planner" / "invited_rooms.json"
    bom_ledger.parent.mkdir(parents=True)
    bom_ledger.write_bytes(b'\xef\xbb\xbf["!a:example.org"]')
    os.mkfifo(agent / "pending_room_invites.json")
    _write(tmp_path / "outside.json", _mode_choices())
    (agent / "agent_modes.json").symlink_to(tmp_path / "outside.json")
    misbound = PersonalRoomRecord(user_id="@bob:example.org", alias="#bob:example.org", source_room_id="!lobby:x")
    _write(agent / "personal_rooms" / f"{personal_room_digest(_ALICE)}.json", misbound.model_dump_json())
    _write(agent / "personal_rooms" / "junk.json", "{}")

    with capture_logs() as logs:
        blockers: list[str] = []
        await migrate_state_root_records(paths, blockers=blockers)

    assert not blockers
    assert (paths.storage_root / "tracking" / "state_root_records_moved.json").exists()
    assert len([log for log in logs if log["log_level"] == "warning"]) == 6
    assert load_invited_rooms(invited_rooms_path(paths, "helper")) == set()
    assert load_invited_rooms(invited_rooms_path(paths, "planner")) == set()
    assert bom_ledger.exists()
    assert load_pending_room_invites(pending_room_invites_path(paths, "helper")) == {}
    assert resolve_agent_mode(paths, agent, "helper", "session") == "standard"
    assert read_personal_room(personal_room_record_path(paths, "helper", _ALICE)) is None
    assert len(list(agent.rglob("*.json"))) == 5


@pytest.mark.asyncio
async def test_startup_moves_records_before_serving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup moves the records before anything reads them."""
    paths = _runtime(tmp_path)

    async def migration(runtime_paths: RuntimePaths, **_kwargs: object) -> None:
        assert runtime_paths == paths
        raise _MigrationRanError

    monkeypatch.setattr(storage_preparation, "migrate_state_root_records", migration)
    with pytest.raises(_MigrationRanError):
        await storage_preparation.prepare_runtime_storage(paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["list", "read"])
async def test_retryable_state_root_record_error_withholds_receipt_and_stamp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Only terminally unsafe records can be skipped while marking this migration complete."""
    from mindroom import legacy_state_root_records  # noqa: PLC0415

    paths = _runtime(tmp_path)
    root = paths.storage_root
    record = root / "agents" / "helper" / "invited_rooms.json"
    _write(record, '["!invited:example.org"]')
    receipt = root / "tracking" / "state_root_records_moved.json"
    denied = PermissionError(13, "denied")
    listdir = type(record).iterdir
    room = PersonalRoomRecord(user_id=_ALICE, alias="#personal:example.org", source_room_id="!lobby:example.org")
    personal = personal_room_record_path(paths, "helper", _ALICE)
    legacy_personal = root / personal.relative_to(root / "tracking")
    _write(legacy_personal, room.model_dump_json())
    old_state = record.parent / "chroma" / "index"
    _write(old_state, "primary state")

    def fail_list(path: Path) -> Iterator[Path]:
        if path == legacy_personal.parent:
            raise denied
        return listdir(path)

    def fail_read(directory: int, name: str, *, max_bytes: int) -> bytes:
        if name == record.name:
            raise denied
        return read_regular_file_within_root(directory, name, max_bytes=max_bytes)

    with monkeypatch.context() as fault:
        if operation == "list":
            fault.setattr(type(record), "iterdir", fail_list)
        else:
            fault.setattr(legacy_state_root_records, "read_regular_file_within_root", fail_read)
        blockers = await storage_preparation.prepare_runtime_storage(paths)
        assert any(blocker.startswith("state_root_records:") for blocker in blockers)
        assert not receipt.exists()
        assert not agent_state_migration_complete(root)
        assert old_state.read_text() == "primary state"
        assert (legacy_personal if operation == "list" else record).exists()
        assert finalize_storage_format(paths, blockers=blockers)[0].status == "older_supported"
        with pytest.raises(StorageFormatError, match="state_root_records:"):
            await main("INFO", paths, api=False)
    blockers = await storage_preparation.prepare_runtime_storage(paths)
    assert not blockers
    assert receipt.exists()
    assert agent_state_migration_complete(root)
    assert load_invited_rooms(invited_rooms_path(paths, "helper")) == {"!invited:example.org"}
    assert read_personal_room(personal) == room
    assert not record.exists()
    assert not legacy_personal.exists()
    assert finalize_storage_format(paths)[0].status == "current"


@pytest.mark.asyncio
async def test_published_state_root_record_is_not_reimported_after_cleanup_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale source must not resurrect a record deleted from tracking after migration."""
    paths = _runtime(tmp_path)
    root = paths.storage_root
    relative = personal_room_record_path(paths, "helper", _ALICE).relative_to(root / "tracking")
    source = root / relative
    target = root / "tracking" / relative
    record = PersonalRoomRecord(user_id=_ALICE, alias="#personal:example.org", source_room_id="!lobby:example.org")
    _write(source, record.model_dump_json())
    unlink = type(source).unlink

    def fail_unlink(path: Path, *, missing_ok: bool = False) -> None:
        if path == source:
            msg = "cannot remove old record"
            raise PermissionError(msg)
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as fault:
        fault.setattr(type(source), "unlink", fail_unlink)
        blockers = await storage_preparation.prepare_runtime_storage(paths)
    assert not blockers
    assert (root / "tracking" / "state_root_records_moved.json").exists()
    assert finalize_storage_format(paths, blockers=blockers)[0].status == "current"
    assert source.exists()
    assert not (root / "agent_state" / relative).exists()
    assert read_personal_room(target) == record
    target.unlink()
    assert not await storage_preparation.prepare_runtime_storage(paths)
    assert not target.exists()
    assert source.exists()
