"""A journal write issued from a second event loop has to come back.

A synchronous tool runs on a worker thread with no loop of its own, and code
there that needs a coroutine gives itself a loop with ``asyncio.run``. Any
journal write that coroutine triggers is therefore issued from a loop that is
not the one the store's writer task lives on. The runtime
loop is still running, so the write itself is fine -- the writer commits it --
but the caller has to be woken on its own loop, and a loop whose only pending
work is that write has no reason to wake unless something tells it to.

When it is not told, the caller never resumes: the row is committed and
visible to every reader, while the coroutine that wrote it waits forever,
holding whatever it was in the middle of publishing.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import TYPE_CHECKING

import pytest

from mindroom.event_journal.approval_signals import ApprovalSignals
from mindroom.event_journal.sqlite_backend import SqliteBackend
from mindroom.event_journal.write_queue import WriteOutcome, _deliver, _outcomes

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.event_journal.backend import Transaction
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.event_journal.write_queue import _QueuedWrite

_RETURN_TIMEOUT_SECONDS = 5.0


class _LoopOwnedFuture(asyncio.Future[list[WriteOutcome]]):
    """A future that rejects reads away from its owning loop."""

    def _assert_owning_loop(self) -> None:
        assert asyncio.get_running_loop() is self.get_loop()

    def cancelled(self) -> bool:
        self._assert_owning_loop()
        return super().cancelled()

    def exception(self) -> BaseException | None:
        self._assert_owning_loop()
        return super().exception()

    def result(self) -> list[WriteOutcome]:
        self._assert_owning_loop()
        return super().result()


def _assert_closed_refusal(outcome: list[BaseException | None], operation_ran: threading.Event) -> None:
    assert len(outcome) == 1
    error = outcome[0]
    assert isinstance(error, RuntimeError)
    assert str(error) == "The event-journal store is closed"
    assert not operation_ran.is_set()


def _stop_test_loops(
    writer_loop: asyncio.AbstractEventLoop,
    writer_thread: threading.Thread,
    bridge: threading.Thread,
    release_handoff: threading.Event,
) -> None:
    """Release a paused handoff and stop every loop thread the test started."""
    release_handoff.set()
    if writer_thread.is_alive():
        if bridge.is_alive():
            bridge.join(_RETURN_TIMEOUT_SECONDS)
        writer_loop.call_soon_threadsafe(writer_loop.stop)
        writer_thread.join(_RETURN_TIMEOUT_SECONDS)
    elif bridge.is_alive():
        restart = threading.Thread(target=writer_loop.run_forever, name="restarted-writer-loop")
        restart.start()
        bridge.join(_RETURN_TIMEOUT_SECONDS)
        writer_loop.call_soon_threadsafe(writer_loop.stop)
        restart.join(_RETURN_TIMEOUT_SECONDS)
        assert not restart.is_alive(), "cleanup could not stop the restarted writer loop"
    assert not writer_thread.is_alive(), "cleanup could not stop the writer loop"
    writer_loop.close()


@pytest.mark.asyncio
async def test_a_write_from_a_second_event_loop_comes_back(tmp_path: Path) -> None:
    """A caller on another loop must resume once its write has committed."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    # The first write is what pins the writer task to this loop, which is the
    # arrangement the bridge then writes into from a loop of its own.
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))

    returned = threading.Event()

    def write_from_its_own_loop() -> None:
        async def claim() -> None:
            # Deliberately unbounded: a timeout would put a timer on this loop
            # and wake it for reasons of its own, which is the very thing the
            # caller cannot rely on.
            await backend.write(lambda transaction: transaction.execute("INSERT INTO claim VALUES (1)"))

        asyncio.run(claim())
        returned.set()

    bridge = threading.Thread(target=write_from_its_own_loop, name="second-loop-writer", daemon=True)
    bridge.start()
    # Joined off this loop so the writer task stays free to drain the queue.
    await asyncio.to_thread(bridge.join, _RETURN_TIMEOUT_SECONDS)

    committed = await backend.read(lambda transaction: transaction.fetchone("SELECT value FROM claim"))
    assert committed is not None, "the write never reached the database, so this proves something else"
    assert returned.is_set(), "the write committed but its caller was never woken"

    await backend.close()


@pytest.mark.asyncio
async def test_cross_loop_report_reads_work_only_on_the_writer_loop() -> None:
    """The caller-loop handoff must contain a plain snapshot, not the writer's future."""
    caller_future: queue.Queue[asyncio.Future[int]] = queue.Queue()
    outcome: list[int] = []

    def wait_on_its_own_loop() -> None:
        async def wait() -> None:
            future = asyncio.get_running_loop().create_future()
            caller_future.put(future)
            outcome.append(await future)

        asyncio.run(wait())

    caller = threading.Thread(target=wait_on_its_own_loop, name="second-loop-caller", daemon=True)
    caller.start()
    future = await asyncio.to_thread(caller_future.get)
    work = _LoopOwnedFuture()
    work.set_result([WriteOutcome(result=7)])

    _deliver(future, _outcomes(work, 1)[0])

    await asyncio.to_thread(caller.join, _RETURN_TIMEOUT_SECONDS)
    assert outcome == [7]


@pytest.mark.asyncio
async def test_a_cross_loop_write_racing_close_is_refused_not_stranded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write admitted across loops must end, even if close() beats it to the queue."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))

    outcome: list[BaseException | None] = []
    operation_ran = threading.Event()

    def insert_claim(transaction: Transaction) -> None:
        operation_ran.set()
        transaction.execute("INSERT INTO claim VALUES (1)")

    def write_from_its_own_loop() -> None:
        async def claim() -> None:
            await backend.write(insert_claim)

        try:
            asyncio.run(claim())
        except BaseException as error:  # the point is only that something ends the wait
            outcome.append(error)
        else:
            outcome.append(None)

    bridge = threading.Thread(target=write_from_its_own_loop, name="second-loop-writer", daemon=True)
    admission_scheduled = threading.Event()
    writer_loop = asyncio.get_running_loop()
    call_soon_threadsafe = writer_loop.call_soon_threadsafe

    def record_admission(callback: Callable[..., object], *args: object) -> asyncio.Handle:
        handle = call_soon_threadsafe(callback, *args)
        if callback == backend._writes._admit:
            admission_scheduled.set()
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(writer_loop, "call_soon_threadsafe", record_admission)
        bridge.start()
        # Block this loop until the bridge has passed the first closed check and
        # scheduled admission here. The queued callback cannot run before close.
        assert admission_scheduled.wait(_RETURN_TIMEOUT_SECONDS), "the bridge never scheduled admission"
    await backend.close()

    await asyncio.to_thread(bridge.join, _RETURN_TIMEOUT_SECONDS)
    _assert_closed_refusal(outcome, operation_ran)


@pytest.mark.asyncio
async def test_close_wakes_a_cross_loop_write_already_waiting_in_the_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Closing must wake a foreign caller whose write was queued behind another write."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))

    blocking_write_started = threading.Event()
    release_blocking_write = threading.Event()

    def block_writer(transaction: Transaction) -> None:
        del transaction
        blocking_write_started.set()
        release_blocking_write.wait()

    blocking_write = asyncio.create_task(backend.write(block_writer))
    await asyncio.to_thread(blocking_write_started.wait)

    outcome: list[BaseException | None] = []
    operation_ran = threading.Event()

    def insert_claim(transaction: Transaction) -> None:
        operation_ran.set()
        transaction.execute("INSERT INTO claim VALUES (1)")

    def write_from_its_own_loop() -> None:
        async def claim() -> None:
            await backend.write(insert_claim)

        try:
            asyncio.run(claim())
        except BaseException as error:  # the point is only that something ends the wait
            outcome.append(error)
        else:
            outcome.append(None)

    bridge = threading.Thread(target=write_from_its_own_loop, name="queued-second-loop-writer", daemon=True)
    admission_completed = asyncio.Event()
    writer_loop = asyncio.get_running_loop()
    call_soon_threadsafe = writer_loop.call_soon_threadsafe

    def record_admission(callback: Callable[..., object], *args: object) -> asyncio.Handle:
        if callback != backend._writes._admit:
            return call_soon_threadsafe(callback, *args)

        def admit_and_record() -> None:
            callback(*args)
            admission_completed.set()

        return call_soon_threadsafe(admit_and_record)

    with monkeypatch.context() as patch:
        patch.setattr(writer_loop, "call_soon_threadsafe", record_admission)
        bridge.start()
        await admission_completed.wait()

    close = asyncio.create_task(backend.close())
    await asyncio.sleep(0)
    release_blocking_write.set()
    await close

    await asyncio.to_thread(bridge.join, _RETURN_TIMEOUT_SECONDS)
    _assert_closed_refusal(outcome, operation_ran)
    await blocking_write


@pytest.mark.asyncio
async def test_close_before_foreign_writer_task_lookup_does_not_recreate_the_writer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A foreign write past its first check must not recreate the writer after close clears it."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))
    writer_loop = asyncio.get_running_loop()
    ensure_writer_task = backend._writes._ensure_writer_task
    call_soon_threadsafe = writer_loop.call_soon_threadsafe
    handoff_reached = threading.Event()
    release_foreign_ensure = threading.Event()
    outcome: list[BaseException | None] = []
    operation_ran = threading.Event()

    def pause_foreign_ensure() -> asyncio.Queue[_QueuedWrite]:
        if threading.current_thread().name == "ensure-race-second-loop-writer":
            handoff_reached.set()
            assert release_foreign_ensure.wait(_RETURN_TIMEOUT_SECONDS), "the test never released writer lookup"
        return ensure_writer_task()

    def record_admission(callback: Callable[..., object], *args: object) -> asyncio.Handle:
        handle = call_soon_threadsafe(callback, *args)
        if callback == backend._writes._admit:
            handoff_reached.set()
        return handle

    def insert_claim(transaction: Transaction) -> None:
        operation_ran.set()
        transaction.execute("INSERT INTO claim VALUES (1)")

    def write_from_its_own_loop() -> None:
        async def claim() -> None:
            await backend.write(insert_claim)

        try:
            asyncio.run(claim())
        except BaseException as error:  # the exact refusal is asserted below
            outcome.append(error)
        else:
            outcome.append(None)

    bridge = threading.Thread(
        target=write_from_its_own_loop,
        name="ensure-race-second-loop-writer",
        daemon=True,
    )
    with monkeypatch.context() as patch:
        patch.setattr(backend._writes, "_ensure_writer_task", pause_foreign_ensure)
        patch.setattr(writer_loop, "call_soon_threadsafe", record_admission)
        bridge.start()
        assert handoff_reached.wait(_RETURN_TIMEOUT_SECONDS), "the foreign write never passed its first closed check"
        await backend.close()
        release_foreign_ensure.set()

    await asyncio.to_thread(bridge.join, _RETURN_TIMEOUT_SECONDS)
    _assert_closed_refusal(outcome, operation_ran)


def test_close_wakes_a_handoff_scheduled_after_the_writer_loop_stops(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown must own a foreign handoff before its callback is scheduled."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    writer_loop = asyncio.new_event_loop()
    writer_ready = threading.Event()
    shutdown_finished = threading.Event()
    writer_thread = threading.Thread(target=writer_loop.run_forever, name="writer-loop")

    async def initialize() -> None:
        await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))
        writer_ready.set()

    handoff_reached = threading.Event()
    release_handoff = threading.Event()
    call_soon_threadsafe = writer_loop.call_soon_threadsafe

    def pause_admission(callback: Callable[..., object], *args: object) -> asyncio.Handle:
        if callback == backend._writes._admit:
            handoff_reached.set()
            assert release_handoff.wait(_RETURN_TIMEOUT_SECONDS), "the test never released admission"
        return call_soon_threadsafe(callback, *args)

    outcome: list[BaseException | None] = []
    operation_ran = threading.Event()

    def insert_claim(transaction: Transaction) -> None:
        operation_ran.set()
        transaction.execute("INSERT INTO claim VALUES (1)")

    def write_from_its_own_loop() -> None:
        try:
            asyncio.run(backend.write(insert_claim))
        except BaseException as error:  # the exact refusal is asserted below
            outcome.append(error)
        else:
            outcome.append(None)

    bridge = threading.Thread(target=write_from_its_own_loop, name="stopped-loop-writer", daemon=True)

    async def close_and_stop() -> None:
        await backend.close()
        shutdown_finished.set()
        writer_loop.stop()

    try:
        writer_loop.call_soon_threadsafe(asyncio.create_task, initialize())
        writer_thread.start()
        assert writer_ready.wait(_RETURN_TIMEOUT_SECONDS), "the writer loop never initialized"
        with monkeypatch.context() as patch:
            patch.setattr(writer_loop, "call_soon_threadsafe", pause_admission)
            bridge.start()
            assert handoff_reached.wait(_RETURN_TIMEOUT_SECONDS), "the foreign write never reached its handoff"
            asyncio.run_coroutine_threadsafe(close_and_stop(), writer_loop)
            assert shutdown_finished.wait(_RETURN_TIMEOUT_SECONDS), "the backend never closed"
            writer_thread.join(_RETURN_TIMEOUT_SECONDS)
            assert not writer_thread.is_alive(), "the writer loop never stopped"
            release_handoff.set()
            bridge.join(_RETURN_TIMEOUT_SECONDS)

        assert not bridge.is_alive(), "the stopped writer loop stranded the foreign write"
        _assert_closed_refusal(outcome, operation_ran)
    finally:
        _stop_test_loops(writer_loop, writer_thread, bridge, release_handoff)


@pytest.mark.asyncio
async def test_a_closed_recorded_writer_loop_refuses_a_cross_loop_write(tmp_path: Path) -> None:
    """A stale closed writer loop must produce the store's closure error, not leak a loop error."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))
    writer_loop = backend._writes._writer_loop
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    operation_ran = threading.Event()

    def insert_claim(transaction: Transaction) -> None:
        operation_ran.set()
        transaction.execute("INSERT INTO claim VALUES (1)")

    backend._writes._writer_loop = closed_loop
    try:
        with pytest.raises(RuntimeError, match=r"^The event-journal store is closed$"):
            await backend.write(insert_claim)
    finally:
        backend._writes._writer_loop = writer_loop
        await backend.close()

    assert not operation_ran.is_set()


@pytest.mark.asyncio
async def test_cancelling_a_cross_loop_write_waits_for_its_statement_to_finish(tmp_path: Path) -> None:
    """Cancellation must wake only after the cross-loop statement releases the writer."""
    backend = SqliteBackend.open(tmp_path / "journal.db", publish=ApprovalSignals().publish)
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))
    statement_started = threading.Event()
    release_statement = threading.Event()
    statement_finished = threading.Event()
    cancellation_sent = threading.Event()
    cancellation_returned = threading.Event()
    outcome: list[BaseException] = []

    def insert_claim(transaction: Transaction) -> None:
        transaction.execute("INSERT INTO claim VALUES (1)")
        statement_started.set()
        assert release_statement.wait(_RETURN_TIMEOUT_SECONDS), "the test never released the statement"
        statement_finished.set()

    def write_from_its_own_loop() -> None:
        async def claim() -> None:
            writing = asyncio.create_task(backend.write(insert_claim))
            assert await asyncio.to_thread(statement_started.wait, _RETURN_TIMEOUT_SECONDS), (
                "the cross-loop statement never started"
            )
            writing.cancel()
            cancellation_sent.set()
            try:
                await writing
            except asyncio.CancelledError as error:
                outcome.append(error)
            finally:
                cancellation_returned.set()

        asyncio.run(claim())

    bridge = threading.Thread(target=write_from_its_own_loop, name="cancelled-second-loop-writer", daemon=True)
    bridge.start()
    try:
        assert await asyncio.to_thread(cancellation_sent.wait, _RETURN_TIMEOUT_SECONDS)
        assert not cancellation_returned.is_set(), "cancellation escaped while the statement still held the writer"
    finally:
        release_statement.set()

    await asyncio.to_thread(bridge.join, _RETURN_TIMEOUT_SECONDS)
    assert cancellation_returned.is_set()
    assert len(outcome) == 1
    assert isinstance(outcome[0], asyncio.CancelledError)
    assert statement_finished.is_set()
    await backend.close()


@pytest.mark.asyncio
async def test_a_second_loop_write_behind_a_running_one_comes_back(
    journal_database: Callable[[], EventJournalStore],
) -> None:
    """A write from another loop that has to wait for the writer must still commit and resume its caller."""
    backend = journal_database().backend
    await backend.write(lambda transaction: transaction.execute("CREATE TABLE claim (value INTEGER)"))
    started = threading.Event()
    release = threading.Event()

    def hold(_transaction: Transaction) -> None:
        started.set()
        release.wait()

    errors: list[BaseException] = []

    def write_from_its_own_loop() -> None:
        async def claim() -> None:
            await backend.write(lambda transaction: transaction.execute("INSERT INTO claim VALUES (1)"))

        try:
            asyncio.run(claim())
        except BaseException as error:
            errors.append(error)

    holding = asyncio.create_task(backend.write(hold))
    try:
        assert await asyncio.to_thread(started.wait, _RETURN_TIMEOUT_SECONDS), "the held write never ran"
        bridge = threading.Thread(target=write_from_its_own_loop, name="second-loop-writer", daemon=True)
        bridge.start()
        # Long enough for the bridge's write to reach the busy writer and wait behind it.
        await asyncio.to_thread(bridge.join, 0.5)
    finally:
        release.set()
    await holding
    await asyncio.to_thread(bridge.join, _RETURN_TIMEOUT_SECONDS)

    assert not errors
    assert not bridge.is_alive(), "the write's caller was never woken"
    committed = await backend.read(lambda transaction: transaction.fetchone("SELECT value FROM claim"))
    assert committed is not None
