"""SQLite event journal contention across independent interpreters."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest

from mindroom.event_journal.models import AdmissionResult
from mindroom.event_journal.store import EventJournalStore
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_event_journal_store import ALICE, _finished_within_grace, admit, bodies

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = pytest.mark.asyncio


# Takes the journal's write lock on a database that is not yet in WAL, which is
# the shape of a bot creating the file, and holds it until told to let go.
# Raw ``sqlite3`` rather than a store, because a store enters WAL as it opens
# and so cannot hold a lock in the state this is here to hold one in.
_HOLD_FRESH_DATABASE_SOURCE = """
import sqlite3
import sys
import time
from pathlib import Path

database, held, release = (Path(argument) for argument in sys.argv[1:4])
database.parent.mkdir(parents=True, exist_ok=True)
connection = sqlite3.connect(database, isolation_level=None)
connection.execute("PRAGMA busy_timeout = 10000")
connection.execute("BEGIN IMMEDIATE")
connection.execute("CREATE TABLE IF NOT EXISTS seed (id INTEGER PRIMARY KEY)")
held.write_text("held")
while not release.exists():
    time.sleep(0.01)
connection.execute("COMMIT")
connection.close()
"""

# Holds a real store's real write transaction open, the way an export installing
# one large hydrated conversation holds it. Only the body of the transaction is
# stand-in: the connection, the queue, the ``BEGIN IMMEDIATE`` and the lock it
# takes are the production ones, and the lock is the whole subject.
_HOLD_STORE_WRITE_SOURCE = """
import asyncio
import sys
import time
from pathlib import Path

from mindroom.event_journal.store import EventJournalStore

database, held, release = (Path(argument) for argument in sys.argv[1:4])


def hold(transaction):
    transaction.execute("PRAGMA user_version = 7")
    held.write_text("held")
    while not release.exists():
        time.sleep(0.01)


async def main():
    store = EventJournalStore.open_sqlite(database)
    await store.backend.write(hold)
    await store.close()


asyncio.run(main())
"""


class TestCrossProcessWriters:
    """What a second OS process writing this journal does to the one beside it.

    A process-local writer queue cannot serialize independent interpreters.
    These tests exercise SQLite's busy timeout with a real second writer;
    administrative exports themselves now run within the bot process.
    """

    @staticmethod
    @asynccontextmanager
    async def _holding_the_write_lock(source: str, tmp_path: Path) -> AsyncIterator[Path]:
        """Run a real second process holding this journal's write lock.

        Entered once that process has the lock and not before, so a body that
        contends is contending with something. Released on the way out however
        the body ended: a test that fails while another process is sitting on
        the lock should report why it failed, not time out waiting for a
        process only it can free.
        """
        script = tmp_path / "hold.py"
        script.write_text(source)
        database = tmp_path / "tracking" / "event_journal.db"
        held = tmp_path / "held"
        release = tmp_path / "release"
        holder = await asyncio.create_subprocess_exec(
            sys.executable,
            str(script),
            str(database),
            str(held),
            str(release),
        )
        try:
            while not held.exists():
                assert holder.returncode is None, "the second process exited before it took the write lock"
                await asyncio.sleep(0.01)
            yield release
        finally:
            release.write_text("release")
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await holder.wait()

    async def test_opening_waits_out_a_write_lock_another_process_holds(self, tmp_path: Path) -> None:
        """A journal being written by another process is opened, not refused.

        Entering WAL is the one statement SQLite will not run the busy handler
        for, so before this the ten-second timeout the rest of the backend
        relies on was zero here: another process that started while the bot was
        still creating the database died on the spot, in single-digit
        milliseconds, having waited for nothing.

        The wait is proven rather than timed. An open that refuses instead of
        waiting is finished long before the grace window, so the assertion that
        it is still running is what separates the two -- and the lock is only
        released afterwards, which means the open can only have succeeded by
        having waited for it.
        """
        database = tmp_path / "tracking" / "event_journal.db"
        async with self._holding_the_write_lock(_HOLD_FRESH_DATABASE_SOURCE, tmp_path) as release:
            opening = asyncio.create_task(asyncio.to_thread(EventJournalStore.open_sqlite, database))
            if await _finished_within_grace(opening):
                # Awaiting it is how the refusal itself gets reported, rather
                # than a bare "this finished too early".
                await opening
                pytest.fail("opening the journal returned at once instead of waiting for the lock")
            release.write_text("release")
            store = await opening
        try:
            assert await admit(store.principal(ALICE), "$after") is AdmissionResult.ADMITTED
        finally:
            await store.close()

    async def test_admission_survives_a_write_lock_another_process_holds(self, tmp_path: Path) -> None:
        """Admission waits through another process's write lock.

        The guarantee the backend actually offers two processes, stated where
        it can be checked: contention delays an admission for as long as the
        other process's transaction runs, and the busy timeout is what turns
        that into a delay instead of a refusal. Past ten seconds it is a
        refusal, which ``journal_ingress`` turns into a declined event rather
        than an accepted one -- so what this pins is the bound, not an absence
        of one.
        """
        database = tmp_path / "tracking" / "event_journal.db"
        store = EventJournalStore.open_sqlite(database)
        try:
            principal = store.principal(ALICE)
            assert await admit(principal, "$before") is AdmissionResult.ADMITTED

            async with self._holding_the_write_lock(_HOLD_STORE_WRITE_SOURCE, tmp_path) as release:
                admitting = asyncio.create_task(admit(principal, "$during"))
                if await _finished_within_grace(admitting):
                    await admitting
                    pytest.fail("admission returned at once instead of waiting for the other writer")
                release.write_text("release")
                assert await admitting is AdmissionResult.ADMITTED

            assert await bodies(principal) == ["$before", "$during"]
        finally:
            await store.close()
