"""Poisoned Matrix sessions recover through the runtime's fleet and admission lifecycle."""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from nio import LocalProtocolError
from nio.durable import DurableSync

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.config.agent import AgentConfig
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.event_journal.store import EventJournalStore
from mindroom.orchestration import poisoned_recovery
from mindroom.orchestration.entity_fleet import EntityStartResults
from mindroom.orchestration.runtime import STARTUP_RETRY_INITIAL_DELAY_SECONDS
from mindroom.runtime_shutdown import ENTITY_REMOVED_SHUTDOWN
from mindroom.startup_errors import PermanentStartupError
from tests.bot_helpers import _run_orchestrator_start_until_ready
from tests.conftest import SETTLE_TIMEOUT_SECONDS, install_bots, swap_fleet_bot
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.test_bot_ready_hook import _agent_bot
from tests.test_durable_ingestion_runtime import _owned_session
from tests.test_orchestrator_runtime import (
    _matrix_free_startup,
    _run_start_retry,
    _startable_bot,
    _startup_waiting_for_first_sync,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(DurableSync, "poisoned"), reason="requires mindroom-nio's durable poison status API")
async def test_poisoned_sync_releases_membership_waiting_for_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outbound commit failure exits sync before ack but still wakes a real membership command."""
    bot = _agent_bot(tmp_path)
    waiting, before_ack = asyncio.Event(), asyncio.Event()
    wait_for_progress = bot._ingestion_admission_progress.wait

    async def observe_wait() -> bool:
        waiting.set()
        return await wait_for_progress()

    async def hold_ack(_receipt_new: bool) -> None:
        before_ack.set()
        await asyncio.Event().wait()

    async def change_membership() -> bool:
        await before_ack.wait()
        # The bot fixture stubs membership for clients without durable sessions.
        return await AgentBot.change_local_membership(bot, "!room:localhost", "leave")

    def fail_commit() -> None:
        msg = "disk full"
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr(bot._ingestion_admission_progress, "wait", observe_wait)
    monkeypatch.setattr(bot, "_on_ingestion_frame_completion", hold_ack)
    async with _owned_session(bot) as session, asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
        skip_crypto_maintenance(session)
        await session._accept_response(b'{"next_batch":"unacknowledged"}')
        command = asyncio.create_task(change_membership())
        sync = asyncio.create_task(bot.sync_forever())
        try:
            await waiting.wait()
            monkeypatch.setattr(session._store.database, "commit", fail_commit)
            with pytest.raises(sqlite3.OperationalError, match="disk full"), session._outbound.transaction():
                pass
            with pytest.raises(LocalProtocolError, match="poisoned"):
                await sync
            with pytest.raises(LocalProtocolError, match="poisoned"):
                await command
        finally:
            sync.cancel()
            command.cancel()
            await asyncio.gather(sync, command, return_exceptions=True)


@pytest.mark.asyncio
async def test_poison_recovery_replaces_only_the_dead_bot_while_responses_are_active(tmp_path: Path) -> None:
    """A live reply on a sibling must not defer a dead client's replacement or be stopped with it."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    live, fresh = _startable_bot("live"), _startable_bot("general")
    install_bots(runtime, {"live": live})
    runtime.running = True
    runtime._runtime_ready_event.set()
    gate = runtime.response_admission_gate
    assert gate.admit()
    for bot in (dead, fresh):
        bot.runtime_paths = runtime.runtime_paths
        bot.ingestion_quiesced = False
        bot.prepare_for_sync_shutdown = AsyncMock()
    dead.matrix_session_poisoned = True
    fresh.matrix_session_poisoned = False
    receiving = asyncio.Event()

    async def receive() -> None:
        receiving.set()
        await asyncio.Event().wait()

    fresh.sync_forever = AsyncMock(side_effect=receive)

    async def before_replacement() -> None:
        assert gate.closed
        assert gate.in_flight_response_count == 1

    with (
        patch.object(runtime, "_create_managed_bot", return_value=fresh),
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch.object(runtime._rooms, "setup", new=AsyncMock()) as setup,
        patch.object(runtime.config_reload, "before_runtime_replacement", side_effect=before_replacement) as before,
    ):
        try:
            runtime.fleet.start_sync([dead])
            await asyncio.wait_for(runtime.fleet._slots["general"].sync_task, SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(runtime._poisoned_recovery._task, SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(receiving.wait(), SETTLE_TIMEOUT_SECONDS)
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=runtime._poisoned_recovery)
            assert runtime.agent_bots["general"] is fresh
            assert runtime.agent_bots["live"] is live
            assert gate.in_flight_response_count == 1
            live.stop.assert_not_awaited()
            fresh.sync_forever.assert_awaited_once()
            setup.assert_awaited_once_with([fresh])
            before.assert_awaited_once()
        finally:
            gate.release()
            await runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [False, True])
async def test_poison_recovery_rechecks_the_generation_after_reload(tmp_path: Path, replace: bool) -> None:
    """A queued callback cannot restart a generation that hot reload already removed or replaced."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    dead.matrix_session_poisoned = True
    replacement = _startable_bot("general") if replace else None
    async with runtime.config_reload._response_admission_apply_lock, runtime._config_update_lock:
        runtime._poisoned_recovery.notify(dead)
        recovery = runtime._poisoned_recovery._task
        swap_fleet_bot(runtime, "general", replacement)
    with (
        patch.object(runtime.fleet, "replace", wraps=runtime.fleet.replace) as replace_entity,
        patch.object(runtime.config_reload, "before_runtime_replacement", new=AsyncMock()) as before,
    ):
        await asyncio.wait_for(recovery, SETTLE_TIMEOUT_SECONDS)
    replace_entity.assert_not_awaited()
    before.assert_not_awaited()
    assert runtime.agent_bots.get("general") is replacement
    assert not runtime._poisoned_recovery._pending
    runtime._poisoned_recovery.notify(dead)
    assert runtime._poisoned_recovery._task is None


@pytest.mark.asyncio
async def test_poison_recovery_during_first_sync_keeps_startup_admission_closed(tmp_path: Path) -> None:
    """First-sync wait leaves the apply lock free, but only startup may publish the replacement's rooms."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    fresh = _startable_bot("general")
    dead.matrix_session_poisoned = True
    dead.prepare_for_sync_shutdown = AsyncMock()
    dead.stop.side_effect = lambda **_: setattr(dead, "running", False)
    original_wait = runtime._wait_for_first_syncs

    async def recover_before_publication(*args: object, **kwargs: object) -> bool:
        runtime._poisoned_recovery.notify(dead)
        await asyncio.wait_for(runtime._poisoned_recovery._task, SETTLE_TIMEOUT_SECONDS)
        assert runtime.response_admission_gate.startup_hold
        assert runtime.response_admission_gate.closed
        assert not runtime._runtime_ready_event.is_set()
        setup.assert_not_awaited()
        bind.assert_not_called()
        return await original_wait(*args, **kwargs)

    with (
        _matrix_free_startup(runtime) as setup,
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch.object(runtime, "_create_managed_bot", return_value=fresh),
        patch.object(runtime, "_wait_for_first_syncs", side_effect=recover_before_publication),
        patch.object(runtime, "_bind_trigger_runtimes", wraps=runtime._bind_trigger_runtimes) as bind,
    ):
        await _run_orchestrator_start_until_ready(runtime, wait_for_startup_maintenance=True)
    setup.assert_awaited_once_with([fresh])
    bind.assert_called_once()


@pytest.mark.asyncio
async def test_poison_recovery_coalesces_bots_and_backs_off_only_the_failure(tmp_path: Path) -> None:
    """A failed router stop must not strand a poisoned peer, and that peer's re-poison backs off too."""
    runtime, _, general = _startup_waiting_for_first_sync(tmp_path)
    owner = _startable_bot(ROUTER_AGENT_NAME)
    install_bots(runtime, {ROUTER_AGENT_NAME: owner})
    runtime.running = True
    owner.matrix_session_poisoned = general.matrix_session_poisoned = True
    calls: list[str] = []
    applied = asyncio.Event()

    async def replace_entity(names: list[str]) -> EntityStartResults:
        (name,) = names
        calls.append(name)
        if name == ROUTER_AGENT_NAME:
            # The coalesced router reports its own poison after entering the apply.
            runtime._poisoned_recovery.notify(owner)
            msg = "disk full during stop"
            raise OSError(msg)
        swap_fleet_bot(runtime, name, _startable_bot(name))
        applied.set()
        return EntityStartResults()

    with (
        patch.object(poisoned_recovery, "time", SimpleNamespace(monotonic=lambda: 100.0)),
        patch.object(runtime.fleet, "replace", side_effect=replace_entity),
    ):
        runtime._poisoned_recovery.notify(general)  # The router's failed sync has not yet reported back.
        try:
            await asyncio.wait_for(applied.wait(), SETTLE_TIMEOUT_SECONDS)
            assert calls == [ROUTER_AGENT_NAME, "general"]
            retry_at = 100.0 + STARTUP_RETRY_INITIAL_DELAY_SECONDS
            pending = runtime._poisoned_recovery._pending
            assert pending == {ROUTER_AGENT_NAME: (retry_at, owner)}
            assert runtime._poisoned_recovery._attempts[ROUTER_AGENT_NAME] == (2, 100.0)
            fresh = runtime.agent_bots["general"]
            fresh.matrix_session_poisoned = True
            runtime._poisoned_recovery.notify(fresh)
            assert pending == {ROUTER_AGENT_NAME: (retry_at, owner), "general": (retry_at, fresh)}
            assert not runtime._config_update_lock.locked()
        finally:
            await runtime.stop()
    assert runtime._poisoned_recovery._task is None
    assert not runtime._poisoned_recovery._pending
    assert calls == [ROUTER_AGENT_NAME, "general"]


@pytest.mark.asyncio
@pytest.mark.parametrize("removed_by_reload", [False, True])
async def test_failed_poison_rebuild_leaves_old_slot_for_retry_or_removal(
    tmp_path: Path,
    removed_by_reload: bool,
) -> None:
    """Construction fails before stop, retaining the old slot for retry or real removal cleanup."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.config.agents["general"] = AgentConfig(display_name="General")
    runtime.running = True
    dead.matrix_session_poisoned = True
    dead.prepare_for_sync_shutdown = AsyncMock()
    dead.leave_rooms = AsyncMock()
    fresh = _startable_bot("general")
    rebuilding = asyncio.Event()
    now = 100.0
    recovery = runtime._poisoned_recovery

    def create_bot(*_args: object) -> AgentBot:
        if not rebuilding.is_set():
            rebuilding.set()
            msg = "transient EIO reading invited room state"
            raise OSError(msg)
        return fresh

    with (
        patch.object(poisoned_recovery, "time", SimpleNamespace(monotonic=lambda: now)),
        patch.object(runtime, "_create_managed_bot", side_effect=create_bot) as create,
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        patch.object(runtime.config_reload, "before_runtime_replacement", new=AsyncMock()) as before,
        patch.object(runtime.scheduled_tasks, "fail_removed", new=AsyncMock()) as fail_schedules,
        patch.object(runtime._approval_recovery, "reconcile_removed_entities", new=AsyncMock(return_value=set())),
        patch.object(EventJournalStore, "end_entity_replies", new=AsyncMock()) as end_replies,
    ):
        try:
            recovery.notify(dead)
            task = recovery._task
            await asyncio.wait_for(rebuilding.wait(), SETTLE_TIMEOUT_SECONDS)
            assert runtime.agent_bots["general"] is dead
            dead.stop.assert_not_awaited()
            assert recovery._pending["general"] == (100.0 + STARTUP_RETRY_INITIAL_DELAY_SECONDS, dead)
            if removed_by_reload:
                async with runtime.config_reload._response_admission_apply_lock, runtime._config_update_lock:
                    await runtime.fleet.remove({"general"})
                    del runtime.config.agents["general"]
                fail_schedules.assert_awaited_once_with({"general"})
                end_replies.assert_awaited_once()
                assert end_replies.await_args.args[0]("general")
                dead.stop.assert_awaited_once_with(shutdown_intent=ENTITY_REMOVED_SHUTDOWN)
            now += STARTUP_RETRY_INITIAL_DELAY_SECONDS
            recovery._wake.set()
            await asyncio.wait_for(task, SETTLE_TIMEOUT_SECONDS)
            assert not recovery._pending
            assert runtime.agent_bots.get("general") is (None if removed_by_reload else fresh)
            assert create.call_count == before.await_count == (1 if removed_by_reload else 2)
            assert fresh.start.await_count == (0 if removed_by_reload else 1)
            dead.stop.assert_awaited_once()
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_poison_recovery_resumes_full_deferred_maintenance_after_start_retry(tmp_path: Path) -> None:
    """Losing the only running generation during maintenance must not discard integration and approval readiness."""
    runtime, config, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    runtime._runtime_ready_event.set()
    dead.matrix_session_poisoned = True
    dead.prepare_for_sync_shutdown = AsyncMock()
    maintenance = runtime._startup_maintenance
    waiting, can_start = asyncio.Event(), asyncio.Event()
    fresh = _startable_bot("general")
    fresh.running = False

    async def wait_for_sync(bots: list[AgentBot], _deadline: float | None) -> None:
        if bots == [dead]:
            waiting.set()
            await asyncio.Event().wait()

    async def start_fresh() -> None:
        if fresh.start.await_count == 1:
            msg = "disk full during start"
            raise OSError(msg)
        await can_start.wait()
        fresh.running = True

    fresh.start.side_effect = start_fresh
    with (
        patch.object(runtime, "_create_managed_bot", return_value=fresh),
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        patch("mindroom.orchestration.entity_fleet.retry_delay_seconds", return_value=0.0),
        patch.object(maintenance, "wait_for_first_syncs", side_effect=wait_for_sync),
        patch.object(maintenance, "cleanup_orphaned_bots", new=AsyncMock()) as cleanup,
        patch.object(maintenance, "mark_runtime_support_ready", new=AsyncMock()) as mark_ready,
        patch.object(runtime._rooms, "setup", new=AsyncMock()) as setup,
        patch.object(runtime, "_bind_integrations") as bind,
        patch.object(runtime, "_sync_runtime_support_services", new=AsyncMock()) as support,
    ):
        try:
            maintenance.start([dead], config)
            await asyncio.wait_for(waiting.wait(), SETTLE_TIMEOUT_SECONDS)
            runtime._poisoned_recovery.notify(dead)
            await asyncio.wait_for(runtime._poisoned_recovery._task, SETTLE_TIMEOUT_SECONDS)
            assert maintenance.task is None
            assert maintenance._deferred_replay
            setup.assert_not_awaited()
            mark_ready.assert_not_awaited()
            retry = runtime.fleet._slots["general"].retry_task
            can_start.set()
            await asyncio.wait_for(retry, SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(maintenance.task, SETTLE_TIMEOUT_SECONDS)
            assert not maintenance._deferred_replay
            cleanup.assert_awaited_once_with(config)
            setup.assert_awaited_once_with([fresh])
            bind.assert_called_once()
            support.assert_awaited_once_with(config)
            mark_ready.assert_awaited_once()
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_rooms_retry_outside_poison_replacement_without_restarting_successor(tmp_path: Path) -> None:
    """Room reconciliation retries outside the apply locks and never replaces the already-started bot."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    runtime._runtime_ready_event.set()
    dead.matrix_session_poisoned = True
    dead.prepare_for_sync_shutdown = AsyncMock()
    fresh = _startable_bot("general")
    retrying = asyncio.Event()
    matrix_recovered = asyncio.Event()

    async def setup_rooms(bots: list[AgentBot]) -> None:
        assert bots == [fresh]
        assert not runtime.config_reload._response_admission_apply_lock.locked()
        assert not runtime._config_update_lock.locked()
        assert not runtime.response_admission_gate.closed
        if setup.await_count == 1:
            msg = "Matrix temporarily unavailable"
            raise OSError(msg)
        retrying.set()
        await matrix_recovered.wait()

    with (
        patch.object(runtime, "_create_managed_bot", return_value=fresh) as create,
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        patch("mindroom.orchestration.runtime.retry_delay_seconds", return_value=0.0),
        patch.object(runtime._rooms, "setup", side_effect=setup_rooms) as setup,
        patch.object(runtime, "_bind_trigger_runtimes", wraps=runtime._bind_trigger_runtimes) as bind,
    ):
        try:
            runtime._poisoned_recovery.notify(dead)
            await asyncio.wait_for(retrying.wait(), SETTLE_TIMEOUT_SECONDS)
            assert bind.call_count == 2  # Both replacement and the failed attempt rebind surviving triggers.
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                async with runtime.config_reload._response_admission_apply_lock, runtime._config_update_lock:
                    assert runtime.response_admission_gate.admit()
                    runtime.response_admission_gate.release()
            matrix_recovered.set()
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=runtime._poisoned_recovery)
            assert setup.await_count == 2
            assert bind.call_count == 3
            assert runtime.agent_bots["general"] is fresh
            fresh.stop.assert_not_awaited()
            fresh.start.assert_awaited_once()
            create.assert_called_once()
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_shutdown_prevents_an_in_progress_poison_replacement_from_starting(tmp_path: Path) -> None:
    """The fleet finishes releasing the poisoned client, but shutdown wins before a replacement can start."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    dead.matrix_session_poisoned = True
    dead.prepare_for_sync_shutdown = AsyncMock()
    stopping, finish = asyncio.Event(), asyncio.Event()

    async def stop_bot(**_kwargs: object) -> None:
        stopping.set()
        await finish.wait()

    dead.stop.side_effect = stop_bot
    fresh = _startable_bot("general")
    with (
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch.object(runtime, "_create_managed_bot", return_value=fresh) as build,
    ):
        runtime._poisoned_recovery.notify(dead)
        await asyncio.wait_for(stopping.wait(), SETTLE_TIMEOUT_SECONDS)
        shutdown = asyncio.create_task(runtime.stop())
        await asyncio.sleep(0)  # stop() marks the runtime stopped before its first await.
        assert not runtime.running
        finish.set()
        await asyncio.wait_for(shutdown, SETTLE_TIMEOUT_SECONDS)
    build.assert_called_once()
    fresh.start.assert_not_awaited()
    assert runtime.agent_bots["general"] is dead
    assert runtime._poisoned_recovery._task is None


@pytest.mark.asyncio
async def test_room_setup_is_replaced_with_its_generation_and_cancelled_on_removal(tmp_path: Path) -> None:
    """A re-poisoned entity gets only its new room task; removal cancels that task too."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    runtime._runtime_ready_event.set()
    recovery = runtime._poisoned_recovery
    first, second = _startable_bot("general"), _startable_bot("general")
    for bot in (dead, first, second):
        bot.prepare_for_sync_shutdown = AsyncMock()
        bot.client = None
    room_started: asyncio.Queue[asyncio.Task[None]] = asyncio.Queue()

    async def wait_for_matrix(_bots: list[AgentBot]) -> None:
        task = asyncio.current_task()
        assert task is not None
        room_started.put_nowait(task)
        await asyncio.Event().wait()

    with (
        patch.object(runtime, "_create_managed_bot", side_effect=[first, second]),
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        patch.object(poisoned_recovery, "retry_delay_seconds", return_value=0),
        patch.object(runtime._rooms, "setup", side_effect=wait_for_matrix) as setup,
        patch.object(runtime._approval_recovery, "reconcile_removed_entities", new=AsyncMock(return_value=set())),
    ):
        try:
            dead.matrix_session_poisoned = True
            recovery.notify(dead)
            old_task = await asyncio.wait_for(room_started.get(), SETTLE_TIMEOUT_SECONDS)
            first.matrix_session_poisoned = True
            recovery.notify(first)
            recovery.notify(first)
            new_task = await asyncio.wait_for(room_started.get(), SETTLE_TIMEOUT_SECONDS)
            assert recovery._room_tasks == {"general": new_task}
            assert old_task.cancelled()
            assert setup.await_count == 2

            await runtime.fleet.remove(["general"])
            assert new_task.cancelled()
            assert not recovery._room_tasks
            assert "general" not in runtime.agent_bots
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_interrupted_startup_maintenance_owns_first_setup_even_after_readiness(tmp_path: Path) -> None:
    """Replayed maintenance must await the successor's first sync before binding triggers or setting up rooms."""
    runtime, config, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    runtime._runtime_ready_event.set()
    dead.matrix_session_poisoned = True
    dead.prepare_for_sync_shutdown = AsyncMock()
    fresh = _startable_bot("general", synced=False)
    old_waiting, fresh_waiting, synced = (asyncio.Event() for _ in range(3))
    maintenance = runtime._startup_maintenance

    async def wait_for_sync(bots: list[AgentBot], _deadline: float | None) -> None:
        if bots == [dead]:
            old_waiting.set()
            await asyncio.Event().wait()
        assert bots == [fresh]
        fresh_waiting.set()
        await synced.wait()

    with (
        patch.object(runtime, "_create_managed_bot", return_value=fresh),
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"general": MagicMock()})),
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        patch.object(maintenance, "wait_for_first_syncs", side_effect=wait_for_sync),
        patch.object(maintenance, "sync_runtime_support", new=AsyncMock()),
        patch.object(runtime._rooms, "setup", new=AsyncMock()) as setup,
        patch.object(runtime, "_bind_trigger_runtimes") as bind,
    ):
        try:
            maintenance.start([dead], config)
            await asyncio.wait_for(old_waiting.wait(), SETTLE_TIMEOUT_SECONDS)
            runtime._poisoned_recovery.notify(dead)
            await asyncio.wait_for(runtime._poisoned_recovery._task, SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(fresh_waiting.wait(), SETTLE_TIMEOUT_SECONDS)
            setup.assert_not_awaited()
            bind.assert_not_called()
            assert not runtime._poisoned_recovery._room_tasks
            synced.set()
            await asyncio.wait_for(maintenance.task, SETTLE_TIMEOUT_SECONDS)
            setup.assert_awaited_once_with([fresh])
            bind.assert_called_once()
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_fleet_start_retry_leaves_room_setup_to_startup_publication(tmp_path: Path) -> None:
    """A retry that succeeds during startup's first-sync wait must not bind or set up rooms itself."""
    runtime, _, slow = _startup_waiting_for_first_sync(tmp_path)
    retrying = _startable_bot("helper")
    retrying.running = False

    async def start_retry() -> None:
        if retrying.start.await_count == 1:
            msg = "first login failed"
            raise RuntimeError(msg)
        retrying.running = True

    retrying.start.side_effect = start_retry
    install_bots(runtime, {"helper": retrying})
    original_wait = runtime._wait_for_first_syncs

    async def retry_before_publication(*args: object, **kwargs: object) -> bool:
        assert not runtime._runtime_ready_event.is_set()
        await _run_start_retry(runtime, "helper")
        retrying.start.assert_awaited()
        assert retrying.running
        setup.assert_not_awaited()
        bind.assert_not_called()
        slow.first_sync_complete = True
        return await original_wait(*args, **kwargs)

    with (
        _matrix_free_startup(runtime) as setup,
        patch.object(runtime, "_wait_for_first_syncs", side_effect=retry_before_publication),
        patch.object(runtime, "_bind_trigger_runtimes") as bind,
    ):
        await _run_orchestrator_start_until_ready(runtime, wait_for_startup_maintenance=True)
    setup.assert_awaited_once_with([slow, retrying])
    bind.assert_called_once()


@pytest.mark.asyncio
async def test_permanent_build_failure_is_not_rediscovered_as_poisoned_work(tmp_path: Path) -> None:
    """A permanent config failure leaves its slot available for removal but does not retry it with peers."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    peer = _startable_bot("peer")
    install_bots(runtime, {"peer": peer})
    recovery = runtime._poisoned_recovery
    dead.matrix_session_poisoned = True

    async def replace_entity(names: list[str]) -> EntityStartResults:
        if names == ["general"]:
            msg = "invalid Matrix credentials"
            raise PermanentStartupError(msg)
        swap_fleet_bot(runtime, "peer", _startable_bot("peer"))
        return EntityStartResults()

    with patch.object(runtime.fleet, "replace", side_effect=replace_entity) as replace:
        try:
            recovery.notify(dead)
            await asyncio.wait_for(recovery._task, SETTLE_TIMEOUT_SECONDS)
            assert runtime.agent_bots["general"] is dead
            peer.matrix_session_poisoned = True
            recovery.notify(peer)
            await asyncio.wait_for(recovery._task, SETTLE_TIMEOUT_SECONDS)
            assert [call.args[0] for call in replace.await_args_list] == [["general"], ["peer"]]
        finally:
            await runtime.stop()


@pytest.mark.asyncio
async def test_router_room_retry_uses_the_current_peer_generation(tmp_path: Path) -> None:
    """A router room retry must not call the retired peer's ensure_rooms after a reload."""
    runtime, _, retired = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    runtime._runtime_ready_event.set()
    router, fresh = _startable_bot(ROUTER_AGENT_NAME), _startable_bot("general")
    install_bots(runtime, {ROUTER_AGENT_NAME: router})
    retired.ensure_rooms = AsyncMock()
    fresh.ensure_rooms = AsyncMock()

    def replace_peer(*_args: object, **_kwargs: object) -> float:
        swap_fleet_bot(runtime, "general", fresh)
        return 0.0

    async def reconcile(bots: list[AgentBot]) -> None:
        if setup.await_count == 1:
            msg = "homeserver unavailable"
            raise OSError(msg)
        for bot in bots:
            if bot.agent_name != ROUTER_AGENT_NAME:
                await bot.ensure_rooms()

    with (
        patch.object(runtime, "_cleanup_orphaned_bots", new=AsyncMock()),
        patch.object(runtime._rooms, "setup", side_effect=reconcile) as setup,
        patch("mindroom.orchestration.runtime.retry_delay_seconds", side_effect=replace_peer),
    ):
        await asyncio.wait_for(runtime._setup_rooms_after_retry(ROUTER_AGENT_NAME), SETTLE_TIMEOUT_SECONDS)

    assert [call.args[0] for call in setup.await_args_list] == [[retired, router], [fresh, router]]
    retired.ensure_rooms.assert_not_awaited()
    fresh.ensure_rooms.assert_awaited_once()


@pytest.mark.asyncio
async def test_recovering_router_and_peer_schedules_only_router_room_pass(tmp_path: Path) -> None:
    """The router's all-bot pass already covers a peer recovered in the same apply."""
    runtime, _, dead = _startup_waiting_for_first_sync(tmp_path)
    runtime.running = True
    runtime._runtime_ready_event.set()
    router = _startable_bot(ROUTER_AGENT_NAME)
    router.matrix_session_poisoned = dead.matrix_session_poisoned = True
    install_bots(runtime, {ROUTER_AGENT_NAME: router})
    recovery = runtime._poisoned_recovery

    async def replace_entity(names: list[str]) -> EntityStartResults:
        (name,) = names
        fresh = _startable_bot(name)
        swap_fleet_bot(runtime, name, fresh)
        return EntityStartResults(started_bots=[fresh])

    with (
        patch.object(runtime.fleet, "replace", side_effect=replace_entity) as replace,
        patch.object(recovery, "setup_rooms_after_retry", new=AsyncMock()) as setup,
    ):
        try:
            recovery.notify(dead)
            assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS, owner=recovery)
            assert replace.await_count == 2
            setup.assert_awaited_once_with(ROUTER_AGENT_NAME)
        finally:
            await runtime.stop()
