"""Isolated reminder databases and deterministic wall clocks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from mindroom.reminders.models import ReminderCreateRequest
from mindroom.reminders.store import ReminderStore
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

ALICE = "@alice:localhost"
BOB = "@bob:localhost"
BOT = "@mindroom_helper:localhost"
ROOM = "!source:localhost"
EVENT = "$original"
DUE = "2030-01-01T00:00:00Z"
LEASE_MS = 120_000


@dataclass
class Clock:
    """A synchronous clock shared with the SQLite threads."""

    now: int = 1_893_456_000_000

    def __call__(self) -> int:
        """Return UTC milliseconds."""
        return self.now

    def at(self, delta_ms: int = 0) -> datetime:
        """Return an aware instant relative to this clock."""
        return datetime.fromtimestamp((self.now + delta_ms) / 1000, UTC)


@pytest.fixture
def paths(tmp_path: Path) -> RuntimePaths:
    """Create a dedicated runtime installation for this test."""
    return test_runtime_paths(tmp_path)


@pytest.fixture
def clock() -> Clock:
    """Freeze today's date."""
    return Clock()


@pytest.fixture
def store(paths: RuntimePaths, clock: Clock) -> ReminderStore:
    """Point every SQLite connection at this test's DB file."""
    return ReminderStore(paths, clock=clock)


def mkdir_group_writable(path: Path, mode: int) -> None:
    """Create a test mount with explicit group permissions."""
    path.mkdir(parents=True)
    # A filesystem may strip setgid if the test process is not in the inherited group.
    os.chown(path, -1, os.getegid())
    path.chmod(mode)


def request_body(clock: Clock, **fields: object) -> ReminderCreateRequest:
    """Build a due reminder with overrides for just the fields being tested."""
    return ReminderCreateRequest.model_validate({"room_id": ROOM, "event_id": EVENT, "due_at": clock.at(), **fields})
