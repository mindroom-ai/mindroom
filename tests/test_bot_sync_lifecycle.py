"""Bot lifecycle: startup ordering and hooks, journal ownership, handled-turn cleanup, and background-task drains."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch
from uuid import uuid4

import nio
import pytest
from fastapi import FastAPI, HTTPException, Request
from nio.durable import DurableSync, SyncBatch

from mindroom.api.app_state import ensure_app_state
from mindroom.background_tasks import create_background_task, wait_for_background_tasks
from mindroom.bot_runtime_view import RunPhase
from mindroom.cancellation import _SYNC_RESTART_CANCEL_MSG, current_task_is_process_shutdown
from mindroom.config.plugin import PluginEntryConfig
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.event_journal.models import EventClass, EventKind
from mindroom.hooks.context import service_hook_bindings
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import EVENT_AGENT_STARTED
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.http_protocol import now_ms
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.matrix_rtc.call_manager import _RoomCall
from mindroom.memory import vector_store
from mindroom.memory.config import vector_collection_name
from mindroom.memory.functions import list_all_agent_memories
from mindroom.plugin_http import ClientUser, RoomMessenger
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.runtime_shutdown import (
    CONFIG_RELOAD_SHUTDOWN,
    ENTITY_REMOVED_SHUTDOWN,
    ORDERLY_SHUTDOWN,
    SYNC_RESTART_SHUTDOWN,
    ShutdownBudget,
)
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.turn_record import TurnRecord
from mindroom.usage.stats import collect_admin_usage
from tests.fakes.scripted_model import ScriptedModel, answer, usage
from tests.history_helpers import _completed_run
from tests.journal_helpers import admit_dispatch_event
from tests.matrix.http_receiver_support import EPOCH, make_bot, mxc_request, unexpected_asgi
from tests.memory_test_support import TestMemoryEmbedder, offline_vector_memory
from tests.runtime_fakes import ReadyRuntime
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import message_origin
from tests.test_matrix_rtc_audio_process import _until, proxy_bridge
from tests.test_matrix_rtc_call_manager import FakeBridge, _client, _manager, _plain_session, _room
from tests.threading_helpers import (
    ThreadingBehaviorTestBase,
    _make_client_mock,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from unittest.mock import Mock

    from mindroom.bot import AgentBot
    from mindroom.runtime_shutdown import RuntimeShutdownIntent


class TestBotSyncLifecycle(ThreadingBehaviorTestBase):
    """Startup, checkpoint certification, redaction ownership, and drain behavior."""

    @pytest.mark.asyncio
    async def test_start_holds_reactions_until_semantic_dispatch_is_released(self, bot: AgentBot) -> None:
        """Durable non-turn work must survive startup without running under stale grants."""
        dispatched = asyncio.Event()

        async def on_reaction(_room: nio.MatrixRoom, _event: nio.ReactionEvent) -> TurnDispatchOutcome:
            dispatched.set()
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED

        dispatcher = bot._journal_dispatcher
        dispatcher.callbacks = replace(dispatcher.callbacks, on_reaction=on_reaction)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        event = nio.ReactionEvent.from_dict(
            {
                "type": "m.reaction",
                "event_id": "$startup-reaction:localhost",
                "sender": "@user:localhost",
                "origin_server_ts": 1,
                "content": {"m.relates_to": {"rel_type": "m.annotation", "event_id": "$target", "key": "ok"}},
            },
        )
        assert isinstance(event, nio.ReactionEvent)
        with (
            patch.object(bot, "_open_owned_matrix_client", AsyncMock(return_value=bot.client)),
            patch.object(bot, "refresh_presence", AsyncMock()),
        ):
            await bot.start()

        try:
            await admit_dispatch_event(dispatcher, room, event, EventKind.REACTION, EventClass.ACTIONABLE)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(dispatched.wait(), timeout=0.05)
            assert await dispatcher.store.is_pending(event.event_id)

            bot.release_pending_turn_journal_replay()
            await asyncio.wait_for(dispatched.wait(), timeout=1.0)
            await dispatcher.drain_once()
            assert not await dispatcher.store.is_pending(event.event_id)
        finally:
            await dispatcher.stop()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "startup_error",
        [RuntimeError("hook boom"), asyncio.CancelledError()],
        ids=["error", "cancel"],
    )
    async def test_start_resets_running_flag_when_agent_started_hooks_fail(
        self,
        bot: AgentBot,
        startup_error: BaseException,
    ) -> None:
        """Startup cleanup should clear running state if EVENT_AGENT_STARTED emission fails."""
        start_client = _make_client_mock(user_id="@mindroom_general:localhost")
        start_client.add_event_callback = MagicMock()
        start_client.add_response_callback = MagicMock()
        start_client.close = AsyncMock()
        ingestion_session = AsyncMock()
        close_order: list[str] = []
        cleanup_error = RuntimeError("ingestion cleanup boom")

        async def close_ingestion() -> None:
            close_order.append("ingestion")
            raise cleanup_error

        async def close_http() -> None:
            close_order.append("http")

        ingestion_session.close.side_effect = close_ingestion
        start_client.close.side_effect = close_http
        hook_registry = MagicMock()
        hook_registry.has_hooks.side_effect = lambda event_name: event_name == EVENT_AGENT_STARTED
        bot.orchestrator.hook_registry_state.registry = hook_registry

        with (
            patch(
                "mindroom.bot.login_agent_owned_session",
                AsyncMock(return_value=SimpleNamespace(client=start_client, session=ingestion_session)),
            ),
            patch.object(bot, "refresh_presence", AsyncMock()),
            patch("mindroom.bot.emit", AsyncMock(side_effect=startup_error)),
            pytest.raises(type(startup_error)),
        ):
            await bot.start()

        start_client.close.assert_awaited_once()
        ingestion_session.close.assert_awaited_once()
        assert close_order == ["ingestion", "http"]
        assert bot.running is False
        assert bot.client is None
        assert bot._ingestion_session is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("failure", ["lookup", "write", "timeout", "system_exit"])
    async def test_required_startup_hook_failure_stops_before_room_reconciliation(
        self,
        bot: AgentBot,
        failure: str,
    ) -> None:
        """Failed room ownership initialization must close startup before cleanup."""
        later_hook = AsyncMock()

        @hook(EVENT_AGENT_STARTED, priority=10, timeout_ms=5, required=True)
        async def retain_rooms(_ctx: object) -> None:
            if failure == "timeout":
                await asyncio.sleep(60)
            if failure == "system_exit":
                raise SystemExit(1)
            msg = f"retention {failure} failed"
            raise OSError(msg)

        @hook(EVENT_AGENT_STARTED, priority=20)
        async def backfill(_ctx: object) -> None:
            await later_hook()

        bot.orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [
                SimpleNamespace(
                    name="room-owner",
                    discovered_hooks=(retain_rooms, backfill),
                    discovered_automations=(),
                    plugin_order=0,
                    entry_config=PluginEntryConfig(path="./plugins/room-owner"),
                ),
            ],
        )
        client = _make_client_mock(user_id="@mindroom_general:localhost")
        session = AsyncMock()
        with (
            patch(
                "mindroom.bot.login_agent_owned_session",
                AsyncMock(return_value=SimpleNamespace(client=client, session=session)),
            ),
            patch.object(bot, "refresh_presence", AsyncMock()),
            pytest.raises(RuntimeError, match="Required startup hook room-owner:retain_rooms failed") as error,
        ):
            await bot.start()

        expected_cause = {"timeout": TimeoutError, "system_exit": SystemExit}.get(failure, OSError)
        assert isinstance(error.value.__cause__, expected_cause)
        later_hook.assert_not_awaited()
        client.close.assert_awaited_once()
        session.close.assert_awaited_once()
        assert bot.client is None
        assert not bot.running

    @pytest.mark.asyncio
    async def test_approval_recovery_retains_owned_store_until_final_send_finishes(self, bot: AgentBot) -> None:
        """A recovery-only FINAL reuses restored owned state and releases both ownership lanes."""
        bot.client = None
        client = _make_client_mock(user_id=bot.agent_user.user_id)
        session = AsyncMock()
        order: list[str] = []

        async def recover(_approval_id: str) -> bool:
            assert bot.client is client
            assert bot._ingestion_session is session
            order.append("final")
            return True

        async def close_session() -> None:
            order.append("session")

        async def close_client() -> None:
            order.append("client")

        session.close.side_effect = close_session
        client.close.side_effect = close_client
        with (
            patch(
                "mindroom.bot.login_agent_owned_session",
                AsyncMock(return_value=SimpleNamespace(client=client, session=session)),
            ),
            patch.object(bot._approval_runner, "recover_approval_final", AsyncMock(side_effect=recover)),
        ):
            assert await bot.recover_approval_final("approval")

        assert order == ["final", "session", "client"]
        assert bot.client is None
        assert bot._ingestion_session is None
        client.sync.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_bot_borrows_its_runtimes_journal_store_and_leaves_it_open(self, bot: AgentBot) -> None:
        """One database holds every principal, so the bot's stop leaves the store open for the other bots of its runtime."""
        store = bot._journal_store
        assert store is bot.orchestrator.event_journal_store()

        await bot.stop()

        await store.existing_generation()

    def test_each_collaborator_holds_the_owners_it_hands_work_to(self, bot: AgentBot) -> None:
        """Collaborators built after the owners they hand work to hold exactly those owners."""
        dispatcher, runner, gate = bot._journal_dispatcher, bot._response_runner, bot._coalescing_gate
        assert bot._turn_store.deps.retry_dispatch_sources == dispatcher.retry_turn_sources
        assert bot._reply_runtime.retry_sources == dispatcher.retry_turn_sources
        assert bot._delivery_gateway.deps.turn_handoff == dispatcher.release_delivered_turn_sources
        assert (
            bot._ingress_validator.deps.settle_ignored_sources == dispatcher.settle_intentionally_ignored_turn_sources
        )
        assert gate._dispatch_turn == bot._turn_dispatcher.handle_prepared_turn
        assert gate._on_dispatch_failure == dispatcher.retry_turn_sources
        assert gate._on_undelivered_source == dispatcher.retry_turn_source
        assert gate._on_intentionally_ignored_sources == dispatcher.settle_intentionally_ignored_turn_sources
        assert gate._wait_for_thread_response_idle == runner.lifecycle_coordinator.wait_for_thread_idle
        assert gate._active_thread_ids_for_room == runner.lifecycle_coordinator.active_thread_ids_for_room
        assert gate._room_scope_is_single_conversation == bot._conversation_resolver.room_is_one_conversation
        # The journal's schedule trigger trusts exactly the senders the entity registry manages.
        assert dispatcher.sender_is_managed(bot.matrix_id.full_id)
        assert not dispatcher.sender_is_managed("@user:localhost")

    @pytest.mark.asyncio
    async def test_live_redaction_callback_only_runs_what_its_admission_ended(self, bot: AgentBot) -> None:
        """Admission already recorded and applied the redaction, so the callback owes only the ended replies' effects."""
        room = nio.MatrixRoom(room_id="!test:localhost", own_user_id="@mindroom_agent:localhost")
        redaction_event = MagicMock(spec=nio.RedactionEvent)
        redaction_event.redacts = "$source:localhost"
        ended = object()

        with (
            patch.object(bot._reply_runtime, "deletions_ended", AsyncMock(return_value=ended)),
            patch.object(bot, "_replies_ended") as replies_ended,
        ):
            await bot._on_redaction(room, redaction_event)

        replies_ended.assert_called_once_with(ended)
        assert not await bot._turn_store.redacted_event_ids(room.room_id, ("$source:localhost",))

    @pytest.mark.asyncio
    async def test_running_bot_prunes_stale_handled_turns_without_a_restart(self, bot: AgentBot) -> None:
        """Turn retention keeps applying while sync runs, not only at startup."""
        await bot._turn_store.warm()
        now = time.time()
        with patch("mindroom.event_journal.turn_rows.time.time", return_value=now - 40 * 24 * 60 * 60):
            await bot._turn_store.record_turn(TurnRecord.create(["$old:localhost"]), room_id="!test:localhost")
        await bot._turn_store.record_turn(TurnRecord.create(["$recent:localhost"]), room_id="!test:localhost")

        async def publish_frame() -> None:
            await bot._run_sync_response_side_effects(receipt_new=True, first_sync_response=False)
            await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

        with (
            patch.object(bot, "_schedule_delivery_recovery"),
            # A grant refresh would schedule turn recovery, which runs a retention pass of its own.
            patch.object(bot.orchestrator.agent_reply_membership_sync, "request_refresh"),
        ):
            await publish_frame()
            assert await bot._turn_store.get_turn_record("$old:localhost") is not None

            bot._next_handled_turn_cleanup_at = 0.0
            await publish_frame()

        assert await bot._turn_store.get_turn_record("$old:localhost") is None
        assert await bot._turn_store.get_turn_record("$recent:localhost") is not None

    @pytest.mark.asyncio
    async def test_handled_turn_cleanup_stops_at_sync_shutdown(self, bot: AgentBot) -> None:
        """Shutdown cancels a running retention pass and schedules no further ones."""
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def blocked_cleanup(**_kwargs: object) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        with (
            patch.object(bot, "_schedule_delivery_recovery"),
            patch.object(bot._turn_store, "cleanup", side_effect=blocked_cleanup) as cleanup,
            # A grant refresh would schedule turn recovery, which runs a retention pass of its own.
            patch.object(bot.orchestrator.agent_reply_membership_sync, "request_refresh"),
        ):
            bot._next_handled_turn_cleanup_at = 0.0
            await bot._run_sync_response_side_effects(receipt_new=True, first_sync_response=False)
            await asyncio.wait_for(started.wait(), timeout=1.0)

            bot._sync_shutdown_budget = ShutdownBudget.start(0.01)
            await asyncio.wait_for(bot.prepare_for_sync_shutdown(), timeout=2.0)
            assert cancelled.is_set()

            bot._next_handled_turn_cleanup_at = 0.0
            await bot._run_sync_response_side_effects(receipt_new=True, first_sync_response=False)
            assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

        assert cleanup.await_count == 1

    @staticmethod
    def _completed_vector_save(bot: AgentBot) -> tuple[Callable[[], None], Path]:
        config, paths = bot._runtime_view.config, bot._runtime_view.runtime_paths
        agent, session_id = "general", "completed"
        identity = build_requester_execution_identity(agent_name=agent, runtime_paths=paths, requester_id="@a:test")
        storage = create_session_storage(agent, config, paths, execution_identity=identity)
        storage.save_replay_seed(
            ConversationSession(kind="agent", session_id=session_id, owner_id=agent),
            [_completed_run("completed")],
        )
        state = resolve_agent_storage(agent, config, paths, identity).state_root
        path = vector_store.vector_memory_path(state)
        queue = bot._response_runner.locked.memory_persistence(
            agent_name=agent,
            config=config,
            plugins=config_plugins(config, paths),
            turn_id="turn",
            memory_exposures=None,
            session_id=session_id,
            execution_identity=identity,
            prompt="The launch is Friday.",
            thread_history=(),
            user_id=identity.requester_id,
            hook_source=None,
            origin=message_origin(),
        )
        assert queue is not None
        return queue, path

    @pytest.mark.asyncio
    async def test_bot_stop_waits_for_admitted_vector_memory_write_and_usage(
        self,
        bot: AgentBot,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The real completed-turn handoff and bot stop cannot leave a blocked SQLite writer behind."""
        config, paths = bot._runtime_view.config, bot._runtime_view.runtime_paths
        queue, path = self._completed_vector_save(bot)
        vector_store.VectorStore(path, vector_collection_name(config), ("agent_general",)).add({}, [])
        entered = threading.Event()
        original = vector_store.open_vector_memory

        @contextmanager
        def observe_write(path: Path, *, write: bool) -> Iterator[sqlite3.Connection | None]:
            if write:
                entered.set()
            with original(path, write=write) as db:
                yield db

        monkeypatch.setattr(vector_store, "open_vector_memory", observe_write)
        model = ScriptedModel([answer('{"memory":[{"text":"The launch is Friday."}]}', usage(50, 20))])
        async with offline_vector_memory(model):
            try:
                with closing(sqlite3.connect(path)) as lock:
                    lock.execute("BEGIN IMMEDIATE")
                    queue()
                    assert await asyncio.to_thread(entered.wait, 5)
                    bot._sync_shutdown_budget = ShutdownBudget.start(0)
                    stopping = asyncio.create_task(bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN))
                    # Even both bounded cancellation passes (three 100ms rounds each) must not certify a stop.
                    done, _ = await asyncio.wait((stopping,), timeout=1.2)
                await asyncio.wait_for(stopping, timeout=5)
                assert not done
                admin_usage = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True)
                breakdown = admin_usage.request_breakdown
                assert breakdown is not None
                [record] = [entry for entry in breakdown if entry.kind == "memory_extraction"]
                assert record.totals.total_tokens == 70
                rows = await list_all_agent_memories("general", config, paths)
                assert [row["memory"] for row in rows] == ["The launch is Friday."]
            finally:
                await wait_for_background_tasks(timeout=5, owner=bot._runtime_view)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("preflight", ["numpy", "sentence_transformers", "huggingface"])
    async def test_bot_restart_does_not_drain_vector_memory_preflight(
        self,
        bot: AgentBot,
        monkeypatch: pytest.MonkeyPatch,
        preflight: str,
    ) -> None:
        """A completed turn blocked before admission can be cancelled without waiting for cache work."""
        config, paths = bot._runtime_view.config, bot._runtime_view.runtime_paths
        queue, path = self._completed_vector_save(bot)
        entered, release, finished = threading.Event(), threading.Event(), threading.Event()
        embedder, model = TestMemoryEmbedder(), ScriptedModel([])

        def pause(*_args: object, **_kwargs: object) -> TestMemoryEmbedder:
            entered.set()
            assert release.wait(8)
            finished.set()
            return embedder

        async with offline_vector_memory(model, embedder=embedder):
            with monkeypatch.context() as patches:
                if preflight == "numpy":
                    patches.setattr("mindroom.memory._vector_backend.ensure_vector_dependencies", pause)
                else:
                    config.memory.embedder.provider = preflight
                    patches.setattr("mindroom.memory.config.create_configured_embedder", pause)
                queue()
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    bot._sync_shutdown_budget = ShutdownBudget.start(0)
                    stopping = asyncio.create_task(bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN))
                    done, _ = await asyncio.wait({stopping}, timeout=1.2)
                    assert not finished.is_set()
                finally:
                    release.set()
                    assert await asyncio.to_thread(finished.wait, 5)
                await asyncio.wait_for(stopping, timeout=5)
        assert done, "cache preflight held the bot restart until release"
        assert not model.requests
        assert not embedder.calls
        assert not path.exists()
        breakdown = collect_admin_usage(config=config, runtime_paths=paths, include_requests=True).request_breakdown
        assert not any(record.kind == "memory_extraction" for record in breakdown or ())

    @pytest.mark.asyncio
    async def test_wait_for_background_tasks_owner_scope_isolated(self, bot: AgentBot) -> None:
        """Scoped waits should not block on background tasks owned by another bot."""
        other_owner = object()
        other_task_started = asyncio.Event()
        release_other_task = asyncio.Event()

        async def other_owner_task() -> None:
            other_task_started.set()
            await release_other_task.wait()

        other_task = create_background_task(
            other_owner_task(),
            name="other_owner_task",
            owner=other_owner,
        )

        await asyncio.wait_for(other_task_started.wait(), timeout=1.0)
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
        assert not other_task.done()

        release_other_task.set()
        await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=other_owner)
        assert other_task.done()

    @pytest.mark.asyncio
    async def test_wait_for_background_tasks_drains_child_tasks_created_during_wait(self) -> None:
        """Owner-scoped draining should keep waiting for child tasks spawned by awaited tasks."""
        owner = object()
        parent_started = asyncio.Event()
        release_parent = asyncio.Event()
        child_started = asyncio.Event()
        release_child = asyncio.Event()
        child_finished = asyncio.Event()

        async def child_task() -> None:
            child_started.set()
            await release_child.wait()
            child_finished.set()

        async def parent_task() -> None:
            parent_started.set()
            await release_parent.wait()
            create_background_task(child_task(), name="child_task", owner=owner)

        parent = create_background_task(parent_task(), name="parent_task", owner=owner)
        await asyncio.wait_for(parent_started.wait(), timeout=1.0)

        drain_task = asyncio.create_task(wait_for_background_tasks(timeout=1.0, owner=owner))
        await asyncio.sleep(0)

        release_parent.set()
        await asyncio.wait_for(child_started.wait(), timeout=1.0)
        assert drain_task.done() is False

        release_child.set()
        await drain_task

        assert parent.done()
        assert child_finished.is_set()

    @pytest.mark.asyncio
    async def test_wait_for_background_tasks_timeout_stops_after_bounded_cancel_rounds(self) -> None:
        """Timed-out draining should return even if cancelled tasks keep spawning replacements."""
        owner = object()
        respawned_count = 0
        respawned_replacement = asyncio.Event()
        allow_respawn = True

        async def respawning_task() -> None:
            nonlocal respawned_count
            try:
                await asyncio.Future()
            finally:
                if allow_respawn:
                    respawned_count += 1
                    respawned_replacement.set()
                    create_background_task(
                        respawning_task(),
                        name=f"respawning_task_{respawned_count}",
                        owner=owner,
                    )

        create_background_task(respawning_task(), name="respawning_task_root", owner=owner)

        try:
            await asyncio.wait_for(wait_for_background_tasks(timeout=0.01, owner=owner), timeout=0.5)
            await asyncio.wait_for(respawned_replacement.wait(), timeout=0.5)
            assert respawned_count >= 1
        finally:
            allow_respawn = False
            await wait_for_background_tasks(timeout=0.05, owner=owner)

    @pytest.mark.asyncio
    async def test_wait_for_background_tasks_timeout_returns_when_task_suppresses_cancel(self) -> None:
        """Timed-out draining should not hang on a task that ignores cancellation."""
        owner = object()
        task_started = asyncio.Event()
        release_task = asyncio.Event()
        cancel_count = 0

        async def stubborn_task() -> None:
            nonlocal cancel_count
            task_started.set()
            while not release_task.is_set():
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    cancel_count += 1
                    if release_task.is_set():
                        raise

        task = create_background_task(stubborn_task(), name="stubborn_task", owner=owner)
        await asyncio.wait_for(task_started.wait(), timeout=1.0)

        try:
            completed = await asyncio.wait_for(
                wait_for_background_tasks(timeout=0.0, owner=owner),
                timeout=1.0,
            )
            assert completed is False
            assert cancel_count >= 1
        finally:
            release_task.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_wait_for_background_tasks_timeout_preserves_shutdown_intent(self) -> None:
        """Timed-out owner task cancellation should preserve shutdown provenance."""
        owner = object()
        task_started = asyncio.Event()
        cancelled_args: list[tuple[object, ...]] = []

        async def never_finishes() -> None:
            task_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError as exc:
                cancelled_args.append(exc.args)
                raise

        create_background_task(never_finishes(), name="sync_restart_cancelled_task", owner=owner)
        await asyncio.wait_for(task_started.wait(), timeout=1.0)

        completed = await wait_for_background_tasks(
            timeout=0.0,
            owner=owner,
            shutdown_intent=SYNC_RESTART_SHUTDOWN,
        )

        assert completed is False
        assert cancelled_args == [(_SYNC_RESTART_CANCEL_MSG,)]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("intent", "hands_off"),
        [(ORDERLY_SHUTDOWN, True), (ENTITY_REMOVED_SHUTDOWN, False)],
        ids=["process-shutdown", "entity-removal"],
    )
    async def test_background_task_drain_only_marks_handoff_to_a_successor(
        self,
        intent: RuntimeShutdownIntent,
        hands_off: bool,
    ) -> None:
        """Cancelled tasks must see handoff on process shutdown, but not on entity removal."""
        owner = object()
        task_started = asyncio.Event()
        process_shutdown_markers: list[bool] = []

        async def never_finishes() -> None:
            task_started.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                process_shutdown_markers.append(current_task_is_process_shutdown())
                raise

        create_background_task(never_finishes(), name="drain_cancelled_task", owner=owner)
        await asyncio.wait_for(task_started.wait(), timeout=1.0)

        completed = await wait_for_background_tasks(timeout=0.0, owner=owner, shutdown_intent=intent)

        assert completed is False
        assert process_shutdown_markers == [hands_off]


class TestBotRunPhase(ThreadingBehaviorTestBase):
    """Which work a bot generation accepts during restart, removal, process shutdown, and ingestion quiesce."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("poisoned", [False, True], ids=["restart", "poison"])
    async def test_poison_fences_active_calls_before_ingestion_cleanup(
        self,
        bot: AgentBot,
        tmp_path: Path,
        poisoned: bool,
    ) -> None:
        """An active call is fenced while the pump is still joining, but survives an ordinary sync failure."""
        waiting, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        ingestion = create_autospec(DurableSync, instance=True)
        ingestion.poisoned = False
        ingestion.next_batch.return_value = None

        async def run_source() -> None:
            await waiting.wait()
            ingestion.poisoned = poisoned
            msg = "sync source failed"
            raise RuntimeError(msg)

        async def wait_for_work() -> None:
            waiting.set()
            try:
                await release.wait()
            finally:
                cleaning.set()
                await release.wait()

        ingestion.run.side_effect = run_source
        ingestion.wait_for_work.side_effect = wait_for_work
        bot._ingestion_session = ingestion

        client, bridge = _client(), FakeBridge()
        call_manager = _manager(client, bridge, tmp_path)
        session = _plain_session(client, bridge)
        fence = MagicMock()
        session.deps.begin_bridge_close = fence
        call_manager._rooms[session.room_id] = _RoomCall(_room(room_id=session.room_id), session=session)
        bot._call_manager = call_manager

        syncing = asyncio.create_task(bot.sync_forever())
        try:
            await asyncio.wait_for(cleaning.wait(), 3)
            assert not syncing.done()
            assert fence.call_count == int(poisoned)
        finally:
            release.set()
            with pytest.raises(RuntimeError, match="sync source failed"):
                await asyncio.wait_for(syncing, 3)

    @pytest.mark.asyncio
    async def test_bot_stop_sends_child_close_before_awaiting_stopped_hook(self, bot: AgentBot, tmp_path: Path) -> None:
        """The real bot-to-manager-to-IPC path closes media even when the bot's lifecycle hook is blocked."""
        entered, release = asyncio.Event(), asyncio.Event()

        async def hold_hook(*_args: object, **_kwargs: object) -> None:
            entered.set()
            await release.wait()

        async with proxy_bridge() as (bridge, children, _processes):
            client = _client()
            call_manager = _manager(client, FakeBridge(), tmp_path)
            session = _plain_session(client, FakeBridge())
            session.deps.bridge = bridge
            session.deps.begin_bridge_close = bridge.begin_close
            call_manager._rooms[session.room_id] = _RoomCall(_room(room_id=session.room_id), session=session)
            bot._call_manager = call_manager
            with patch.object(bot, "_emit_agent_lifecycle_event", hold_hook):
                stopping = asyncio.create_task(bot.stop())
                try:
                    await asyncio.wait_for(entered.wait(), 3)
                    await _until(lambda: bool(children) and ("fence_shutdown",) in children[0].calls)
                    assert not stopping.done()
                    assert bot.call_manager is call_manager
                finally:
                    release.set()
                    await asyncio.wait_for(stopping, 5)

    @pytest.mark.asyncio
    async def test_process_shutdown_rejects_a_call_manager_built_after_the_boundary(self, bot: AgentBot) -> None:
        """An optional-dependency wait cannot install fresh MatrixRTC callbacks after process shutdown."""
        entered, release = asyncio.Event(), asyncio.Event()
        manager = MagicMock(shutdown=AsyncMock())
        client = _make_client_mock()

        async def build(**_kwargs: object) -> MagicMock:
            entered.set()
            await release.wait()
            return manager

        with patch("mindroom.bot.maybe_build_call_manager", build):
            installing = asyncio.create_task(bot._register_call_manager_callbacks(client))
            try:
                await asyncio.wait_for(entered.wait(), 3)
                bot.begin_process_shutdown()
            finally:
                release.set()
                await asyncio.wait_for(installing, 3)
        assert bot.call_manager is None
        client.add_to_device_callback.assert_not_called()
        manager.shutdown.assert_awaited_once()

    @staticmethod
    async def _accepts_waiting_responses(bot: AgentBot) -> bool:
        return await asyncio.wait_for(bot._runtime_view.wait_for_admission_or_shutdown(), timeout=1.0)

    @staticmethod
    async def _stage_sync_frame(bot: AgentBot) -> tuple[Mock, SyncBatch]:
        """Keep one frame available to the pump and make the room leave wait for its acknowledgement."""
        batch = SyncBatch(uuid4(), 1, (), completes_sync=True)
        principal = bot.journal_principal()
        consumer = await principal.load_or_create_ingestion_consumer(new_generation=uuid4())
        await principal.bind_ingestion_stream(generation=consumer.generation, stream_id=batch.stream_id)
        frame_acked = asyncio.Event()
        idle = asyncio.Event()
        session = create_autospec(DurableSync, instance=True)
        session.run.side_effect = idle.wait
        session.wait_for_work.side_effect = idle.wait
        session.next_batch.side_effect = lambda: None if frame_acked.is_set() else batch
        session.ack.side_effect = lambda _batch: frame_acked.set()
        session.wait_for_membership_idle.side_effect = frame_acked.wait
        session.change_membership.return_value = True
        bot._ingestion_session = session
        return session, batch

    @pytest.mark.asyncio
    async def test_a_restart_drain_refuses_waiting_responses_until_the_next_sync_loop(self, bot: AgentBot) -> None:
        """A sync restart refuses work waiting for admission but keeps owned responses, and the next loop reopens."""
        assert await self._accepts_waiting_responses(bot)
        bot._sync_shutdown_budget = ShutdownBudget.start(0.01)

        await asyncio.wait_for(bot.prepare_for_sync_shutdown(shutdown_intent=SYNC_RESTART_SHUTDOWN), timeout=2.0)

        assert not await self._accepts_waiting_responses(bot)
        # Owned and inbox responses still drain; only a process shutdown refuses them.
        assert bot._runtime_view.phase is RunPhase.DRAINING
        bot.mark_sync_loop_started()
        assert await self._accepts_waiting_responses(bot)

    @pytest.mark.asyncio
    async def test_config_reload_drains_matrix_http_refusals_before_closing_client(self, bot: AgentBot) -> None:
        """Cancel and join only the retiring bot's blocked refusal send before releasing its client."""
        target = MatrixHttpTarget(unexpected_asgi, EPOCH)
        admission = target.request_admission
        admission.max_in_flight = 1
        receiver = make_bot(
            target,
            bot.runtime_paths,
            user="@user:localhost",
            bot_id=bot.matrix_id.full_id,
            start_task=partial(bot.create_owned_task, name="matrix_http"),
        )
        peer = make_bot(target, bot.runtime_paths, user="@other:localhost", bot_id="@mindroom_other:localhost")
        bot.client = receiver.client
        loop = asyncio.get_running_loop()
        blocked, peer_blocked = loop.create_future(), loop.create_future()
        started, peer_started, joined = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def send(
            entered: asyncio.Event,
            pending: asyncio.Future[None],
            *_args: object,
            **_kwargs: object,
        ) -> None:
            entered.set()
            try:
                await pending
            finally:
                if pending is blocked:
                    # Cancelling the send is not enough: close must wait for its cleanup.
                    await asyncio.sleep(0)
                    joined.set()

        async def close() -> None:
            assert joined.is_set(), "receiver's refusal send must finish before its client closes"

        receiver.client.encrypted_to_device.side_effect = partial(send, started, blocked)
        receiver.client.close.side_effect = close
        peer.client.encrypted_to_device.side_effect = partial(send, peer_started, peer_blocked)
        raw = mxc_request(expires_at_ms=now_ms() + 10_000)
        holder = PinnedMatrixDevice("@holder:localhost", "DEVICE", "DEVICE")
        held_key = (holder.user_id, holder.device_id, "held")
        assert admission.reserve(held_key, holder) is None
        try:
            async with asyncio.timeout(3):
                # schedule() returns the receiver's synchronous admission result.
                assert receiver.schedule(raw) is None
                assert peer.schedule(raw) is None
                await started.wait()
                await peer_started.wait()
                bot._sync_shutdown_budget = ShutdownBudget.start(0)
                await bot.stop(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
            receiver.client.close.assert_awaited_once()
            assert not peer_blocked.done()
            assert not target.closing
        finally:
            await target.drain(timeout_seconds=0)
            del admission.active[held_key]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("already_draining", [False, True], ids=["accepting", "draining"])
    async def test_removal_keeps_sync_usable_for_leave_without_reopening_work(
        self,
        bot: AgentBot,
        already_draining: bool,
    ) -> None:
        """A reconnect can acknowledge a frame for room leave, but cannot reopen a retiring generation."""
        bot.running = True
        assert bot.client is not None
        bot.client.device_id = "TEST_DEVICE"
        bot.mark_sync_loop_started()
        membership_sync = bot.orchestrator.agent_reply_membership_sync
        assert membership_sync.observer_frame_settled(bot.matrix_id.full_id)
        if already_draining:
            bot._runtime_view.begin_draining()

        session, batch = await self._stage_sync_frame(bot)
        await bot.prepare_for_sync_shutdown(shutdown_intent=ENTITY_REMOVED_SHUTDOWN)
        budget = bot._sync_shutdown_budget
        assert budget is not None
        assert not bot.observes_room_members
        bot._deferred_stop_required = True

        with patch.object(membership_sync, "observer_loop_started", wraps=membership_sync.observer_loop_started) as arm:
            bot.mark_sync_loop_started()

        sync = asyncio.create_task(bot.sync_forever())
        try:
            assert await asyncio.wait_for(bot.change_local_membership(bot.rooms[0], "leave"), SETTLE_TIMEOUT_SECONDS)
            assert not sync.done()
            assert not bot.observes_room_members
        finally:
            sync.cancel()
            await asyncio.gather(sync, return_exceptions=True)

        session.ack.assert_awaited_once_with(batch)
        session.change_membership.assert_awaited_once()
        session.quiesce.assert_not_awaited()
        assert bot.running
        assert not bot.ingestion_quiesced
        assert bot.seconds_since_last_sync_activity() is not None
        assert not bot.first_sync_complete
        arm.assert_not_called()
        assert bot._sync_shutdown_budget is budget
        assert bot.deferred_stop_required
        assert bot._runtime_view.phase is RunPhase.RETIRING
        assert bot._runtime_view.resume() is False
        bot._runtime_view.begin_draining()  # A later generic drain must not make retirement resumable.
        assert bot._runtime_view.phase is RunPhase.RETIRING
        assert not bot.accepting_work
        assert not await self._accepts_waiting_responses(bot)

    @pytest.mark.asyncio
    async def test_a_drain_refuses_a_response_already_waiting_for_admission(self, bot: AgentBot) -> None:
        """A response waiting while a config apply holds admission closed is refused when a drain begins."""
        gate = bot.orchestrator.response_admission_gate
        gate.close()
        try:
            waiting = asyncio.create_task(bot._runtime_view.wait_for_admission_or_shutdown())
            await asyncio.sleep(0)
            assert not waiting.done()
            bot._sync_shutdown_budget = ShutdownBudget.start(0.01)
            await asyncio.wait_for(bot.prepare_for_sync_shutdown(shutdown_intent=SYNC_RESTART_SHUTDOWN), timeout=2.0)
            assert await asyncio.wait_for(waiting, timeout=1.0) is False
        finally:
            gate.reopen()

    @pytest.mark.asyncio
    async def test_a_response_waiting_for_admission_enters_once_the_apply_reopens_it(self, bot: AgentBot) -> None:
        """A response that waited out a config apply is admitted when the gate reopens."""
        gate = bot.orchestrator.response_admission_gate
        gate.close()
        waiting = asyncio.create_task(bot._runtime_view.wait_for_admission_or_shutdown())
        await asyncio.sleep(0)
        assert not waiting.done()
        gate.reopen()
        assert await asyncio.wait_for(waiting, timeout=1.0) is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("intent", [SYNC_RESTART_SHUTDOWN, ENTITY_REMOVED_SHUTDOWN], ids=["restart", "removal"])
    async def test_a_drain_after_process_shutdown_keeps_the_generation_shut_down(
        self,
        bot: AgentBot,
        intent: RuntimeShutdownIntent,
    ) -> None:
        """A stop that drains after process shutdown begins cannot demote the shutdown phase."""
        bot.begin_process_shutdown()
        bot._sync_shutdown_budget = ShutdownBudget.start(0.01)

        await asyncio.wait_for(bot.prepare_for_sync_shutdown(shutdown_intent=intent), timeout=2.0)

        assert bot._runtime_view.phase is RunPhase.SHUTTING_DOWN

    @pytest.mark.asyncio
    async def test_process_shutdown_refuses_everything_and_no_sync_loop_reopens_it(self, bot: AgentBot) -> None:
        """Orderly process shutdown closes admission for good, including new inbox responses."""
        bot.begin_process_shutdown()

        assert not await self._accepts_waiting_responses(bot)
        assert bot._runtime_view.phase is RunPhase.SHUTTING_DOWN
        bot.mark_sync_loop_started()
        assert not await self._accepts_waiting_responses(bot)
        assert bot._runtime_view.phase is RunPhase.SHUTTING_DOWN

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stop", ["shutdown", "quiesce"])
    async def test_open_gate_admits_draining_work_but_refuses_new_work(self, bot: AgentBot, stop: str) -> None:
        """After either latch, only the replacement fence can use an open gate."""
        gate = bot.orchestrator.response_admission_gate
        async with bot.new_work_admission_fence():
            assert gate.in_flight_response_count == 1
        if stop == "shutdown":
            bot.begin_process_shutdown()
        else:
            await bot.quiesce_matrix_ingestion()
        assert not gate.closed
        async with bot.admission_fence():
            assert gate.in_flight_response_count == 1
        with pytest.raises(ResponseAdmissionRefusedError):
            async with bot.new_work_admission_fence():
                pytest.fail("new work ran after admission closed")
        assert gate.close_if_idle()
        gate.reopen()

    @pytest.mark.asyncio
    async def test_drain_refuses_new_work_already_waiting_on_the_replacement_gate(self, bot: AgentBot) -> None:
        """A waiter wakes on a drain without doing work or leaking a replacement slot."""
        gate = bot.orchestrator.response_admission_gate
        gate.close()
        started = asyncio.Event()

        async def start_work() -> None:
            started.set()
            async with bot.new_work_admission_fence():
                pytest.fail("new work ran during a drain")

        waiting = asyncio.create_task(start_work())
        await asyncio.wait_for(started.wait(), timeout=1)
        assert not waiting.done()
        bot._sync_shutdown_budget = ShutdownBudget.start(0.01)
        await asyncio.wait_for(bot.prepare_for_sync_shutdown(shutdown_intent=SYNC_RESTART_SHUTDOWN), timeout=2)
        with pytest.raises(ResponseAdmissionRefusedError):
            await asyncio.wait_for(waiting, timeout=1)
        gate.reopen()
        assert gate.close_if_idle()
        gate.reopen()

    @pytest.mark.asyncio
    async def test_shutdown_keeps_steward_state_writes_but_refuses_a_new_plugin_post(self, bot: AgentBot) -> None:
        """A draining hook can finish through the same generation that rejects a fresh HTTP send."""
        assert isinstance(bot.orchestrator, ReadyRuntime)
        bot.orchestrator.steward = bot.agent_name
        bot.running = True
        client = bot.client
        assert isinstance(client, AsyncMock)
        room = nio.MatrixRoom("!test:localhost", bot.matrix_id.full_id)
        client.rooms[room.room_id] = room
        app = FastAPI()
        ensure_app_state(app).room_bots = bot.orchestrator.agent_bots
        messenger = RoomMessenger(
            ClientUser("@user:localhost"),
            Request({"type": "http", "app": app}),
            room.room_id,
            "sample",
        )
        bindings = service_hook_bindings(bot.orchestrator, HookRegistryState(HookRegistry.empty()))
        assert bindings.room_state_putter is not None

        bot.begin_process_shutdown()

        tags = {"tags": {"done": True}}
        assert await bindings.room_state_putter(room.room_id, "com.sample.tags", "$thread", tags)
        client.room_put_state.assert_awaited_once_with(room.room_id, "com.sample.tags", tags, state_key="$thread")
        with pytest.raises(HTTPException, match="The message could not be sent") as exc:
            await messenger.notice("new work")
        assert exc.value.status_code == 503
        client.room_send.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_a_quiesced_generation_stays_closed_after_its_drain(self, bot: AgentBot) -> None:
        """Once the fleet quiesces a bot's ingestion before stopping it, a late sync loop cannot reopen admission."""
        bot._ingestion_session = None
        await bot.quiesce_matrix_ingestion()
        bot._sync_shutdown_budget = ShutdownBudget.start(0.01)
        await asyncio.wait_for(bot.prepare_for_sync_shutdown(shutdown_intent=SYNC_RESTART_SHUTDOWN), timeout=2.0)

        bot.mark_sync_loop_started()

        assert not await self._accepts_waiting_responses(bot)
