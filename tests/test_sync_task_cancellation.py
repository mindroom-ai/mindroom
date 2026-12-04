"""Test that sync tasks are properly cancelled when agents are restarted."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import time
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from fastapi import FastAPI
from nio import LocalProtocolError, RoomSendResponse
from structlog.testing import capture_logs

from mindroom import runtime_shutdown
from mindroom.api import main as api_main
from mindroom.api.app_state import ensure_app_state
from mindroom.approval.manager import get_approval_store, shutdown_approval_manager
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.bot_runtime_view import BotRuntimeState
from mindroom.cancellation import (
    SYNC_RESTART_CANCEL_MSG,
    USER_STOP_CANCEL_MSG,
    cancel_failure_reason,
    cancel_message_for_source,
)
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.auth import AuthorizationConfig
from mindroom.config.main import Config
from mindroom.config.matrix import MatrixSyncConfig
from mindroom.config.models import BackgroundToolJobsConfig, ModelConfig
from mindroom.constants import ROUTER_AGENT_NAME, RuntimePaths
from mindroom.delivery_gateway import SendTextRequest
from mindroom.email_invites import store as email_invite_store
from mindroom.event_journal.matrix_delivery import DeliveryStage, RecoveryOutcome
from mindroom.hooks import HookRegistry, HookRegistryState
from mindroom.integrations import bind_integrations
from mindroom.journal_dispatch import JournalDispatcher
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.health import (
    get_matrix_sync_health_snapshot,
    mark_matrix_ingestion_progress,
    mark_matrix_sync_loop_started,
    mark_matrix_sync_success,
    reset_matrix_sync_health,
)
from mindroom.matrix.identity import MatrixID
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.users import AgentMatrixUser
from mindroom.message_target import MessageTarget
from mindroom.orchestration import entity_fleet
from mindroom.orchestration import runtime as runtime_helpers
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestration.entity_fleet import EntityFleet, EntityFleetHooks, EntityStartResults
from mindroom.orchestration.runtime import (
    _MatrixSyncStalledError,
    _SyncIteration,
    classify_cancel_source,
    is_sync_restart_cancel,
    log_cancelled_response,
    log_cancelled_response_source,
    matrix_ingestion_grace_seconds,
    matrix_sync_startup_timeout_seconds,
    run_shutdown_step,
    sync_forever_with_restart,
)
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.reply_turn.inbox import InboxResponses, _InboxResponseOwnership
from mindroom.runtime_shutdown import (
    CONFIG_RELOAD_SHUTDOWN,
    ENTITY_REMOVED_SHUTDOWN,
    GENERIC_SHUTDOWN,
    ORDERLY_SHUTDOWN,
    RESPONSE_FINALIZATION_TIMEOUT_SECONDS,
    SYNC_RESTART_SHUTDOWN,
    SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS,
    ResponseShutdownTimeoutError,
    RuntimeShutdownIntent,
    ShutdownBudget,
)
from mindroom.slack.delivery import SlackRuntime
from mindroom.slack.integration import bound_slack_runtime
from mindroom.tool_jobs.instances import get_background_runtime
from tests.bot_helpers import make_test_agent_bot
from tests.reply_turn_helpers import runner_for

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.config.load_attempt import ConfigLoad
    from mindroom.event_journal import EventJournalStore
from mindroom.config.runtime import validate_config_with_runtime
from tests.conftest import (
    SETTLE_TIMEOUT_SECONDS,
    TEST_PASSWORD,
    bind_runtime_paths,
    install_bots,
    install_personal_room_shutdown_mock,
    install_runtime_journal_support,
    make_matrix_client_mock,
    orchestrator_runtime_paths,
    published_config_load,
    runtime_paths_for,
    swap_fleet_bot,
    test_runtime_paths,
    write_config_yaml,
)


async def _complete_frame(bot: AgentBot, index: int = 0) -> None:
    """Drive runtime side effects through the durable completion owner."""
    del index
    await bot._on_ingestion_frame_completion(True)


def _shutdown_bot_mock() -> AsyncMock:
    """Model the typed ownership snapshots used by orchestrator shutdown."""
    return AsyncMock(
        spec=AgentBot,
        running=False,
        pending_response_owner_count=0,
        pending_response_phase_counts={},
        deferred_stop_phase=None,
        deferred_stop_required=False,
    )


def _fake_runtime_paths(**env_overrides: str) -> RuntimePaths:
    """Build a minimal ``RuntimePaths`` for watchdog tests."""
    fake = Path("/var/empty/mindroom-test")
    return RuntimePaths(
        config_path=fake / "config.yaml",
        config_dir=fake,
        env_path=fake / ".env",
        storage_root=fake / "data",
        process_env={"MATRIX_HOMESERVER": "http://localhost:8008", **env_overrides},
    )


def _configure_mock_access(
    config: MagicMock,
    *,
    members_of_rooms: dict[str, list[str]] | None = None,
) -> None:
    """Give a narrow Config mock concrete membership-schema fields."""
    grants = members_of_rooms or {}
    config.authorization = AuthorizationConfig()
    config.administrators = []
    config.router = SimpleNamespace(
        access=ResponderAccessConfig(current_room_members=False, members_of_rooms=[]),
    )
    for agent_name, agent in config.agents.items():
        agent.rooms = []
        agent.access = ResponderAccessConfig(members_of_rooms=grants.get(agent_name, []))


class _FakeBot:
    """Minimal bot stub for watchdog tests."""

    def __init__(self, **env_overrides: str) -> None:
        self.agent_name = "test_agent"
        self.running = True
        self.last_sync_time = None
        self._last_sync_monotonic: float | None = None
        self._first_sync_done = False
        self.ingestion_quiesced = False
        self.matrix_session_poisoned = False
        self._durable_ingestion_progress_generation: int | None = None
        self.sync_calls = 0
        self.first_call_cancelled = False
        self.first_call_cancel_args: tuple[object, ...] = ()
        self.prepare_for_sync_shutdown_calls = 0
        self.prepare_for_sync_shutdown_cancel_messages: list[str | None] = []
        self.membership_invalidations: list[str] = []
        self.runtime_paths = _fake_runtime_paths(**env_overrides)

    def mark_sync_loop_started(self) -> None:
        """Accept work again for a fresh sync loop, as the real bot does unless ingestion is quiesced."""

    def reset_watchdog_clock(self) -> None:
        self._last_sync_monotonic = None

    def invalidate_agent_reply_memberships(self, *, reason: str) -> None:
        """Record fail-closed router membership invalidations."""
        self.membership_invalidations.append(reason)

    def seconds_since_last_sync_activity(self) -> float | None:
        if self._last_sync_monotonic is None:
            return None
        return time.monotonic() - self._last_sync_monotonic

    def durable_ingestion_progress_generation(self) -> int | None:
        return self._durable_ingestion_progress_generation

    @property
    def in_flight_response_count(self) -> int:
        """Return the fake bot's active response count."""
        return 0

    async def sync_forever(self) -> None:
        self.sync_calls += 1
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            if self.sync_calls == 1:
                self.first_call_cancelled = True
                self.first_call_cancel_args = exc.args
            raise

    async def quiesce_matrix_ingestion(self) -> None:
        """Mirror the real bot's no-session clean-stop boundary."""

    async def prepare_for_sync_shutdown(
        self,
        *,
        shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN,
    ) -> None:
        self.prepare_for_sync_shutdown_calls += 1
        self.prepare_for_sync_shutdown_cancel_messages.append(shutdown_intent.cancel_source)


class _ResponseOwningBot(_FakeBot):
    """Fake sync transport plus independently owned response tasks."""

    def __init__(self) -> None:
        super().__init__()
        self.live_sync_count = 0
        self.max_live_sync_count = 0
        self.sync_starts: asyncio.Queue[int] = asyncio.Queue()
        self.sync_releases: dict[int, asyncio.Event] = {}
        self.response_finish = asyncio.Event()
        self.response_tasks: list[asyncio.Task[None]] = []
        self.response_cancel_sources: list[str] = []
        self.response_completions = 0

    @property
    def in_flight_response_count(self) -> int:
        """Return response tasks whose single owner has not settled them."""
        return sum(not task.done() for task in self.response_tasks)

    def start_responses(self, count: int) -> None:
        """Start deterministic responses blocked on one shared completion event."""
        self.response_tasks.extend(
            asyncio.create_task(self._run_response(), name=f"owned_response_{index}") for index in range(count)
        )

    async def _run_response(self) -> None:
        try:
            await self.response_finish.wait()
        except asyncio.CancelledError as exc:
            self.response_cancel_sources.append(classify_cancel_source(exc))
            raise
        self.response_completions += 1

    async def sync_forever(self) -> None:
        self.sync_calls += 1
        iteration = self.sync_calls
        release = self.sync_releases.setdefault(iteration, asyncio.Event())
        self.live_sync_count += 1
        self.max_live_sync_count = max(self.max_live_sync_count, self.live_sync_count)
        await self.sync_starts.put(iteration)
        try:
            await release.wait()
        finally:
            self.live_sync_count -= 1

    async def prepare_for_sync_shutdown(
        self,
        *,
        shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN,
    ) -> None:
        await super().prepare_for_sync_shutdown(shutdown_intent=shutdown_intent)
        cancel_message = cancel_message_for_source(shutdown_intent.cancel_source)
        active_responses = [task for task in self.response_tasks if not task.done()]
        for task in active_responses:
            if cancel_message is None:
                task.cancel()
            else:
                task.cancel(msg=cancel_message)
        await asyncio.gather(*active_responses, return_exceptions=True)


def _install_deterministic_stalls(
    monkeypatch: pytest.MonkeyPatch,
    *,
    stall_count: int,
) -> None:
    """Replace watchdog timing with a fixed number of immediate stalls."""
    remaining_stalls = stall_count

    async def watch(
        _bot: _FakeBot,
        sync_task: asyncio.Task[object],
        watchdog_cancelled_sync: asyncio.Event,
    ) -> None:
        nonlocal remaining_stalls
        if remaining_stalls == 0:
            await sync_task
            return
        remaining_stalls -= 1
        watchdog_cancelled_sync.set()
        sync_task.cancel(msg=SYNC_RESTART_CANCEL_MSG)
        await asyncio.gather(sync_task, return_exceptions=True)
        msg = "Matrix sync loop stalled"
        raise _MatrixSyncStalledError(msg)

    monkeypatch.setattr(_SyncIteration, "_watch", staticmethod(watch))
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", lambda: 0.0)


async def _finish_responses_and_stop_transport(
    bot: _ResponseOwningBot,
    *,
    final_sync_iteration: int,
    supervisor: asyncio.Task[None],
) -> None:
    """Complete responses once, then stop the final receive loop cleanly."""
    bot.response_finish.set()
    await asyncio.gather(*bot.response_tasks)
    bot.running = False
    bot.sync_releases[final_sync_iteration].set()
    await supervisor


@pytest.mark.asyncio
async def test_sync_forever_cancels_iteration_before_checkpoint_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sync callbacks must be stopped before shutdown drain can certify a checkpoint."""
    bot = _FakeBot()
    call_order: list[str] = []

    async def prepare_for_sync_shutdown(**_kwargs: object) -> None:
        call_order.append("prepare")

    class FakeIteration:
        async def wait(self) -> None:
            bot.running = False

        async def cancel(self, *, shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN) -> None:
            assert shutdown_intent == GENERIC_SHUTDOWN
            call_order.append("cancel")

    bot.prepare_for_sync_shutdown = prepare_for_sync_shutdown
    monkeypatch.setattr(_SyncIteration, "start", lambda _bot: FakeIteration())

    await sync_forever_with_restart(bot)

    assert call_order == ["cancel", "prepare"]


@pytest.mark.asyncio
async def test_sync_supervisor_does_not_restart_quiesced_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A clean-stop source return must not start a replacement receive loop."""
    bot = _FakeBot()
    starts = 0

    class FakeIteration:
        async def wait(self) -> None:
            bot.ingestion_quiesced = True

        async def cancel(
            self,
            *,
            shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN,
        ) -> None:
            assert shutdown_intent == GENERIC_SHUTDOWN

    def start_iteration(_bot: _FakeBot) -> FakeIteration:
        nonlocal starts
        starts += 1
        return FakeIteration()

    monkeypatch.setattr(_SyncIteration, "start", start_iteration)
    monkeypatch.setattr(
        runtime_helpers,
        "retry_delay_seconds",
        lambda *_args, **_kwargs: 0.0,
    )

    with capture_logs() as logs:
        await sync_forever_with_restart(bot, max_retries=2)

    assert starts == 1
    assert not any(entry["event"] in {"sync_loop_returned_while_bot_running", "restarting_sync_loop"} for entry in logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["commit", "external_write", "backoff"])
async def test_poisoned_sync_stops_retrying(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A commit failure, even between iterations, hands the dead client back to its owner once."""
    bot = _FakeBot()
    during_backoff = failure == "backoff"
    error = sqlite3.OperationalError("disk full") if failure == "commit" else LocalProtocolError("sync unavailable")

    async def fail_sync() -> None:
        bot.sync_calls += 1
        bot.matrix_session_poisoned = not during_backoff
        raise error

    bot.sync_forever = fail_sync

    def retry_delay(*_args: object, **_kwargs: object) -> float:
        assert during_backoff, "an already poisoned session must not enter retry backoff"
        asyncio.get_running_loop().call_soon(setattr, bot, "matrix_session_poisoned", True)
        return 0.0

    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", retry_delay)
    notified = MagicMock()
    with capture_logs() as logs:
        await sync_forever_with_restart(bot, max_retries=2, on_session_poisoned=notified)

    notified.assert_called_once_with(bot)
    assert bot.sync_calls == 1
    assert bot.prepare_for_sync_shutdown_calls == 0
    assert bot.membership_invalidations == (["sync_failure"] if during_backoff else []) + ["session_poisoned"]
    restart = next(log for log in logs if log.get("restart_reason_category") == "session_poisoned")
    assert (restart["event"], restart["resulting_action"], restart["will_retry"], restart["retry_count"]) == (
        "matrix_sync_transport_restart",
        "stop_runtime",
        False,
        int(during_backoff),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", ["stop", "quiesce", "cancel"])
async def test_shutdown_wins_over_poisoned_sync(shutdown: str) -> None:
    """A simultaneous poisoned session cannot request a runtime failure during intentional shutdown."""
    bot = _FakeBot()
    notified = MagicMock()

    async def finish_sync() -> None:
        bot.matrix_session_poisoned = True
        if shutdown == "cancel":
            raise asyncio.CancelledError
        bot.running = shutdown != "stop"
        bot.ingestion_quiesced = shutdown == "quiesce"
        msg = "disk full"
        raise sqlite3.OperationalError(msg)

    bot.sync_forever = finish_sync
    await sync_forever_with_restart(bot, on_session_poisoned=notified)
    notified.assert_not_called()
    assert "session_poisoned" not in bot.membership_invalidations


@pytest.mark.asyncio
async def test_bot_stop_does_not_rethrow_a_completed_journal_lane_failure(tmp_path: Path) -> None:
    """A stop retry can finish after the first stop reports a faulted journal lane."""
    account = AgentMatrixUser("test_agent", "@test_agent:localhost", "Test Agent", password=TEST_PASSWORD)
    bot = make_test_agent_bot(account, runtime_paths=test_runtime_paths(tmp_path), config=Config(), rooms=[])

    async def disk_full() -> None:
        msg = "disk full"
        raise sqlite3.OperationalError(msg)

    lane = asyncio.create_task(disk_full())
    await asyncio.wait({lane})
    worker = bot._journal_dispatcher._worker
    worker._lanes["!room:localhost"] = lane
    with pytest.raises(sqlite3.OperationalError, match="disk full"):
        await bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN)
    assert not worker._lanes
    await bot.stop(shutdown_intent=SYNC_RESTART_SHUTDOWN)


@pytest.mark.asyncio
async def test_sync_watchdog_waits_for_quiesced_source_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watchdog tick must not cancel the final source commit."""
    bot = _FakeBot()
    source_started = asyncio.Event()
    allow_source_commit = asyncio.Event()
    source_committed = asyncio.Event()
    source_cancelled = asyncio.Event()
    watchdog_polled = asyncio.Event()
    release_watchdog_poll = asyncio.Event()

    async def request_quiesce_during_poll(_delay: float) -> None:
        bot.ingestion_quiesced = True
        watchdog_polled.set()
        await release_watchdog_poll.wait()

    async def held_source_commit() -> None:
        source_started.set()
        try:
            await allow_source_commit.wait()
        except asyncio.CancelledError:
            source_cancelled.set()
            raise
        source_committed.set()

    monkeypatch.setattr(runtime_helpers.asyncio, "sleep", request_quiesce_during_poll)
    bot.sync_forever = held_source_commit
    supervisor = asyncio.create_task(sync_forever_with_restart(bot, max_retries=1))

    try:
        await asyncio.wait_for(source_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        await asyncio.wait_for(watchdog_polled.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        release_watchdog_poll.set()
        done, _ = await asyncio.wait({supervisor}, timeout=0.05)
        assert not done
        assert not source_cancelled.is_set()
        allow_source_commit.set()
        release_watchdog_poll.set()
        await asyncio.wait_for(supervisor, timeout=SETTLE_TIMEOUT_SECONDS)
    finally:
        allow_source_commit.set()
        if not supervisor.done():
            supervisor.cancel()
        await asyncio.gather(supervisor, return_exceptions=True)

    assert source_committed.is_set()
    assert not source_cancelled.is_set()


@pytest.mark.asyncio
async def test_ingestion_quiesce_marks_supervisor_stop_intent() -> None:
    """The terminal source barrier owns the one supervisor-stop write."""
    bot = object.__new__(AgentBot)
    bot._runtime_view = BotRuntimeState(orchestrator=MagicMock())
    bot._ingestion_session = AsyncMock()
    bot.invalidate_agent_reply_memberships = MagicMock()  # type: ignore[method-assign]

    await AgentBot.quiesce_matrix_ingestion(bot)

    assert bot.ingestion_quiesced is True
    bot._ingestion_session.quiesce.assert_awaited_once()
    bot.invalidate_agent_reply_memberships.assert_called_once_with(reason="observer_stopping")


@pytest.mark.asyncio
async def test_sync_forever_with_restart_restarts_stalled_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Watchdog should cancel and restart a sync loop that stops making progress."""
    bot = _FakeBot()
    bot.agent_name = "stalled_agent"

    # Arm the monotonic clock so the steady-state watchdog fires.
    original_mark = bot.mark_sync_loop_started

    def arm_and_mark() -> None:
        original_mark()
        bot._last_sync_monotonic = time.monotonic()

    bot.mark_sync_loop_started = arm_and_mark

    # On 2nd call, stop the bot so the loop exits cleanly.
    original_sync = bot.sync_forever

    async def sync_then_stop() -> None:
        if bot.sync_calls > 0:
            # 2nd call — stop immediately
            bot.running = False
            return
        await original_sync()

    bot.sync_forever = sync_then_stop

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", lambda: 0.0)

    await sync_forever_with_restart(bot, max_retries=2)

    assert bot.first_call_cancelled is True
    assert bot.first_call_cancel_args == (SYNC_RESTART_CANCEL_MSG,)
    assert bot.sync_calls == 1  # sync_forever called once, then sync_then_stop stopped
    assert bot.prepare_for_sync_shutdown_calls == 1
    assert bot.prepare_for_sync_shutdown_cancel_messages == [None]


@pytest.mark.asyncio
async def test_watchdog_restart_preserves_one_active_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """One stalled receive loop must not cancel, retry, or duplicate an active response."""
    bot = _ResponseOwningBot()
    bot.start_responses(1)
    _install_deterministic_stalls(monkeypatch, stall_count=1)

    with capture_logs() as logs:
        supervisor = asyncio.create_task(sync_forever_with_restart(bot, max_retries=3))
        assert await bot.sync_starts.get() == 1
        assert await bot.sync_starts.get() == 2

        assert bot.live_sync_count == 1
        assert bot.in_flight_response_count == 1
        assert not bot.response_tasks[0].done()
        assert bot.response_cancel_sources == []

        await _finish_responses_and_stop_transport(bot, final_sync_iteration=2, supervisor=supervisor)

    assert bot.response_completions == 1
    assert bot.response_cancel_sources == []
    restart_logs = [entry for entry in logs if entry["event"] == "matrix_sync_transport_restart"]
    assert len(restart_logs) == 1
    assert restart_logs[0]["active_response_count"] == 1
    assert restart_logs[0]["restart_reason_category"] == "watchdog_stall"
    assert restart_logs[0]["resulting_action"] == "restart_receive_loop"
    # Attribute the flapping entity without naming any Matrix conversation.
    assert restart_logs[0]["agent"] == "test_agent"
    assert not {"room_id", "event_id", "user_id"} & restart_logs[0].keys()


@pytest.mark.asyncio
async def test_watchdog_restart_preserves_several_active_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    """One receive-loop restart must leave every active response with its original owner."""
    bot = _ResponseOwningBot()
    bot.start_responses(3)
    _install_deterministic_stalls(monkeypatch, stall_count=1)

    supervisor = asyncio.create_task(sync_forever_with_restart(bot, max_retries=3))
    assert await bot.sync_starts.get() == 1
    assert await bot.sync_starts.get() == 2

    assert bot.in_flight_response_count == 3
    assert all(not task.done() for task in bot.response_tasks)
    assert bot.response_cancel_sources == []

    await _finish_responses_and_stop_transport(bot, final_sync_iteration=2, supervisor=supervisor)

    assert bot.response_completions == 3
    assert bot.response_cancel_sources == []


@pytest.mark.asyncio
async def test_repeated_watchdog_restarts_keep_one_sync_loop_and_response_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeated stalls must replace receive loops serially without touching responses."""
    bot = _ResponseOwningBot()
    bot.start_responses(2)
    _install_deterministic_stalls(monkeypatch, stall_count=3)

    supervisor = asyncio.create_task(sync_forever_with_restart(bot, max_retries=5))
    assert [await bot.sync_starts.get() for _ in range(4)] == [1, 2, 3, 4]

    assert bot.sync_calls == 4
    assert bot.live_sync_count == 1
    assert bot.max_live_sync_count == 1
    assert bot.in_flight_response_count == 2
    assert bot.response_cancel_sources == []

    await _finish_responses_and_stop_transport(bot, final_sync_iteration=4, supervisor=supervisor)

    assert bot.live_sync_count == 0
    assert bot.response_completions == 2
    assert bot.response_cancel_sources == []


@pytest.mark.asyncio
async def test_fleet_restart_stop_completes_with_real_supervisor_task(monkeypatch: pytest.MonkeyPatch) -> None:
    """A restart stop finishes promptly when it cancels the real sync supervisor the fleet started."""
    bot = _FakeBot()
    bot.agent_name = "agent1"
    bot.stop = AsyncMock(side_effect=lambda **_kwargs: setattr(bot, "running", False))
    sync_started = asyncio.Event()

    async def blocking_sync() -> None:
        sync_started.set()
        await _FakeBot.sync_forever(bot)

    bot.sync_forever = blocking_sync
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    fleet = EntityFleet(
        EntityFleetHooks(
            create_bots=AsyncMock(return_value={}),
            before_start=AsyncMock(),
            start_blocked=lambda _entity_names: set(),
            entities_changing=AsyncMock(),
            entities_started=AsyncMock(),
            setup_rooms_after_retry=AsyncMock(),
            reconcile_removed=AsyncMock(return_value=set()),
            end_replies=AsyncMock(),
        ),
    )
    fleet.add("agent1", cast("AgentBot", bot))
    fleet.start_sync([cast("AgentBot", bot)])
    await asyncio.wait_for(sync_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    started_at = time.monotonic()
    # A measured window, not a hang bound: the test checks that stopping is prompt.
    await asyncio.wait_for(fleet.stop({"agent1"}), timeout=2.0)

    assert time.monotonic() - started_at <= 2.0
    assert bot.first_call_cancelled
    assert not fleet.names
    assert bot.prepare_for_sync_shutdown_calls == 1
    assert bot.prepare_for_sync_shutdown_cancel_messages == ["sync_restart"]
    bot.stop.assert_awaited_once_with(shutdown_intent=SYNC_RESTART_SHUTDOWN)


@pytest.mark.asyncio
async def test_config_reload_cancellation_keeps_interruption_and_retry_semantics() -> None:
    """Full bot replacement must still cancel and queue recovery for active responses."""
    bot = _ResponseOwningBot()
    bot.start_responses(1)

    supervisor = asyncio.create_task(sync_forever_with_restart(bot))
    assert await bot.sync_starts.get() == 1
    supervisor.cancel(msg=SYNC_RESTART_CANCEL_MSG)
    await supervisor
    assert bot.live_sync_count == 0
    assert bot.in_flight_response_count == 1

    await bot.prepare_for_sync_shutdown(shutdown_intent=SYNC_RESTART_SHUTDOWN)

    assert bot.in_flight_response_count == 0
    assert bot.response_completions == 0
    assert bot.response_cancel_sources == ["sync_restart"]
    assert bot.prepare_for_sync_shutdown_cancel_messages == ["sync_restart"]


@pytest.mark.asyncio
async def test_process_shutdown_cancellation_stays_prompt_without_sync_retry() -> None:
    """Process shutdown must still cancel active work without mislabeling it as transport recovery."""
    bot = _ResponseOwningBot()
    bot.start_responses(1)

    supervisor = asyncio.create_task(sync_forever_with_restart(bot))
    assert await bot.sync_starts.get() == 1
    supervisor.cancel()
    await supervisor
    assert bot.live_sync_count == 0
    assert bot.in_flight_response_count == 1

    await bot.prepare_for_sync_shutdown(shutdown_intent=ORDERLY_SHUTDOWN)

    assert bot.in_flight_response_count == 0
    assert bot.response_completions == 0
    assert bot.response_cancel_sources == ["interrupted"]
    assert bot.prepare_for_sync_shutdown_cancel_messages == [None]


@pytest.mark.asyncio
async def test_process_shutdown_signals_responses_before_coalescing_drain() -> None:
    """Busy response cleanup starts while the shared shutdown budget is still available."""
    runner = runner_for(MagicMock())
    response_started = asyncio.Event()

    async def response() -> None:
        response_started.set()
        await asyncio.Event().wait()

    response_task = runner.inbox.track_inbox_response(
        response(),
        name="test_early_process_shutdown_response",
        recovery_proof_ready=lambda: True,
        room_id="!room:example.org",
    )
    await asyncio.wait_for(response_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    cancellation_seen_at_coalescing: list[bool] = []
    drain_result = SimpleNamespace(
        completed=True,
        released_reservation_count=0,
        cancelled_unready_count=0,
        failed_ready_count=0,
        dropped_ready_count=0,
        dispatch_failure_count=0,
        dispatch_cancelled_count=0,
        admission_deferred_count=1,
    )

    async def drain_coalescing(**_kwargs: object) -> SimpleNamespace:
        cancellation_seen_at_coalescing.append(response_task.cancelling() > 0)
        return drain_result

    bot = object.__new__(AgentBot)
    install_personal_room_shutdown_mock(bot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="busy",
        user_id="@mindroom_busy:localhost",
        display_name="Busy",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=None)
    bot._sync_shutdown_budget = None
    bot._delivery_recovery_wake = MagicMock()
    bot._response_runner = runner
    bot._coalescing_gate = MagicMock(drain_all=AsyncMock(side_effect=drain_coalescing))
    bot.logger = MagicMock()

    with patch("mindroom.bot.wait_for_background_tasks", new=AsyncMock(return_value=True)):
        await bot.prepare_for_sync_shutdown(shutdown_intent=ORDERLY_SHUTDOWN)

    assert cancellation_seen_at_coalescing == [True]
    assert response_task.cancelled()
    assert (
        call(
            "coalescing_admission_deferred_for_durable_recovery",
            agent_name="busy",
            admission_deferred_count=1,
        )
        in bot.logger.info.call_args_list
    )


@pytest.mark.asyncio
async def test_process_shutdown_fences_matrix_transport_before_response_drain() -> None:
    """Orderly owner drain cannot start another Matrix request."""
    request_count = 0
    session_closed = False

    class ProbeSession:
        async def request(self, *_args: object, **_kwargs: object) -> object:
            nonlocal request_count
            request_count += 1
            return SimpleNamespace(status=200)

        async def close(self) -> None:
            nonlocal session_closed
            session_closed = True

    client = MindRoomAsyncClient("https://example.org", "@mindroom_busy:example.org")
    client.client_session = ProbeSession()  # type: ignore[assignment]
    drain_result = SimpleNamespace(
        completed=True,
        released_reservation_count=0,
        cancelled_unready_count=0,
        failed_ready_count=0,
        dropped_ready_count=0,
        dispatch_failure_count=0,
        dispatch_cancelled_count=0,
        admission_deferred_count=0,
    )

    async def drain_coalescing(**_kwargs: object) -> SimpleNamespace:
        with pytest.raises(
            RuntimeError,
            match="transport is fenced for process shutdown",
        ):
            await client.send("GET", "/_matrix/client/v3/account/whoami")
        return drain_result

    bot = object.__new__(AgentBot)
    install_personal_room_shutdown_mock(bot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="busy",
        user_id="@mindroom_busy:localhost",
        display_name="Busy",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=client)
    bot._sync_shutdown_budget = None
    bot._delivery_recovery_wake = MagicMock()
    bot._response_runner = runner_for(MagicMock())
    bot._coalescing_gate = MagicMock(drain_all=AsyncMock(side_effect=drain_coalescing))
    bot.logger = MagicMock()

    try:
        with patch("mindroom.bot.wait_for_background_tasks", new=AsyncMock(return_value=True)):
            await bot.prepare_for_sync_shutdown(shutdown_intent=ORDERLY_SHUTDOWN)
    finally:
        await client.close()

    assert session_closed is True
    assert request_count == 0


@pytest.mark.asyncio
async def test_process_shutdown_preparation_does_not_wait_for_transport_close() -> None:
    """Transport teardown cannot consume the bounded response-drain window."""
    close_started = asyncio.Event()
    release_close = asyncio.Event()
    coalescing_drained = asyncio.Event()

    class BlockingSession:
        async def request(self, *_args: object, **_kwargs: object) -> object:
            message = "fenced shutdown reached the HTTP session"
            raise AssertionError(message)

        async def close(self) -> None:
            close_started.set()
            await release_close.wait()

    client = MindRoomAsyncClient("https://example.org", "@mindroom_busy:example.org")
    client.client_session = BlockingSession()  # type: ignore[assignment]
    drain_result = SimpleNamespace(
        completed=True,
        released_reservation_count=0,
        cancelled_unready_count=0,
        failed_ready_count=0,
        dropped_ready_count=0,
        dispatch_failure_count=0,
        dispatch_cancelled_count=0,
        admission_deferred_count=0,
    )

    async def drain_coalescing(**_kwargs: object) -> SimpleNamespace:
        with pytest.raises(
            RuntimeError,
            match="transport is fenced for process shutdown",
        ):
            await client.send("GET", "/_matrix/client/v3/account/whoami")
        coalescing_drained.set()
        return drain_result

    bot = object.__new__(AgentBot)
    install_personal_room_shutdown_mock(bot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="busy",
        user_id="@mindroom_busy:localhost",
        display_name="Busy",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=client)
    bot._sync_shutdown_budget = None
    bot._delivery_recovery_wake = MagicMock()
    bot._response_runner = runner_for(MagicMock())
    bot._coalescing_gate = MagicMock(drain_all=AsyncMock(side_effect=drain_coalescing))
    bot.logger = MagicMock()

    try:
        with patch("mindroom.bot.wait_for_background_tasks", new=AsyncMock(return_value=True)):
            # Below the preparation budget, which would end a stuck preparation on its own.
            await asyncio.wait_for(
                bot.prepare_for_sync_shutdown(shutdown_intent=ORDERLY_SHUTDOWN),
                timeout=SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS / 2,
            )
        assert coalescing_drained.is_set()
        assert not close_started.is_set()
    finally:
        release_close.set()
        await client.close()


@pytest.mark.asyncio
async def test_router_process_shutdown_fences_transport_before_first_await() -> None:
    """Shutdown preparation cannot yield before new Matrix sends are refused."""
    router_cleanup_started = asyncio.Event()
    release_router_cleanup = asyncio.Event()

    class ProbeSession:
        async def request(self, *_args: object, **_kwargs: object) -> object:
            message = "router send reached the HTTP session before the shutdown fence"
            raise AssertionError(message)

        async def close(self) -> None:
            return

    client = MindRoomAsyncClient("https://example.org", "@mindroom_router:example.org")
    client.client_session = ProbeSession()  # type: ignore[assignment]
    drain_result = SimpleNamespace(
        completed=True,
        released_reservation_count=0,
        cancelled_unready_count=0,
        failed_ready_count=0,
        dropped_ready_count=0,
        dispatch_failure_count=0,
        dispatch_cancelled_count=0,
        admission_deferred_count=0,
    )

    async def block_router_cleanup(**_kwargs: object) -> None:
        router_cleanup_started.set()
        await release_router_cleanup.wait()

    bot = object.__new__(AgentBot)
    install_personal_room_shutdown_mock(bot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name=ROUTER_AGENT_NAME,
        user_id="@mindroom_router:localhost",
        display_name="Router",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=client)
    bot._sync_shutdown_budget = None
    bot._delivery_recovery_wake = MagicMock()
    bot._response_runner = runner_for(MagicMock())
    bot._coalescing_gate = MagicMock(drain_all=AsyncMock(return_value=drain_result))
    # The first await of shutdown preparation, after the transport fence.
    bot._personal_room_lifecycle.cancel_reconciliation = AsyncMock(side_effect=block_router_cleanup)
    bot.logger = MagicMock()

    with patch("mindroom.bot.wait_for_background_tasks", new=AsyncMock(return_value=True)):
        preparation = asyncio.create_task(
            bot.prepare_for_sync_shutdown(shutdown_intent=ORDERLY_SHUTDOWN),
        )
        # Below the preparation budget, which would end a stuck preparation on its own.
        await asyncio.wait_for(router_cleanup_started.wait(), timeout=SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS / 2)
        try:
            with pytest.raises(
                RuntimeError,
                match="transport is fenced for process shutdown",
            ):
                await client.send("GET", "/_matrix/client/v3/account/whoami")
        finally:
            release_router_cleanup.set()
            await asyncio.wait_for(preparation, timeout=SETTLE_TIMEOUT_SECONDS)
            await client.close()


@pytest.mark.asyncio
async def test_cancellation_during_replacement_leaves_no_sync_or_response_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after one replacement starts must settle every owned task."""
    bot = _ResponseOwningBot()
    bot.start_responses(2)
    _install_deterministic_stalls(monkeypatch, stall_count=1)

    supervisor = asyncio.create_task(sync_forever_with_restart(bot, max_retries=3))
    assert await bot.sync_starts.get() == 1
    assert await bot.sync_starts.get() == 2
    supervisor.cancel()
    await supervisor

    assert bot.live_sync_count == 0
    assert bot.in_flight_response_count == 2
    await bot.prepare_for_sync_shutdown()

    assert bot.in_flight_response_count == 0
    assert all(task.done() for task in bot.response_tasks)
    assert bot.response_cancel_sources == ["interrupted", "interrupted"]
    assert not [
        task
        for task in asyncio.all_tasks()
        if not task.done() and task.get_name() in {"matrix_sync_test_agent", "matrix_sync_watchdog_test_agent"}
    ]


@pytest.mark.asyncio
async def test_replacement_start_failure_is_visible_bounded_and_preserves_response_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed replacement start must exhaust visibly without duplicating response ownership."""
    bot = _ResponseOwningBot()
    bot.start_responses(1)
    start_calls = 0
    cleanup_calls = 0

    class StalledIteration:
        async def wait(self) -> None:
            msg = "Matrix sync loop stalled"
            raise _MatrixSyncStalledError(msg)

        async def cancel(self, *, shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN) -> None:
            nonlocal cleanup_calls
            assert shutdown_intent == GENERIC_SHUTDOWN
            cleanup_calls += 1

    def start_iteration(_bot: _ResponseOwningBot) -> StalledIteration:
        nonlocal start_calls
        start_calls += 1
        if start_calls == 1:
            return StalledIteration()
        msg = "replacement sync start failed"
        raise RuntimeError(msg)

    logger = MagicMock()
    monkeypatch.setattr(_SyncIteration, "start", start_iteration)
    monkeypatch.setattr(runtime_helpers, "logger", logger)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", lambda: 0.0)

    await sync_forever_with_restart(bot, max_retries=2)

    assert start_calls == 2
    assert cleanup_calls == 1
    assert bot.prepare_for_sync_shutdown_calls == 0
    assert bot.in_flight_response_count == 1
    assert not bot.response_tasks[0].done()
    assert bot.response_cancel_sources == []
    logger.exception.assert_any_call(
        "sync_loop_failed",
        agent="test_agent",
        retry_count=2,
    )
    logger.error.assert_any_call(
        "sync_loop_retries_exhausted",
        agent="test_agent",
        retry_count=2,
        max_retries=2,
        restart_reason_category="sync_failure",
    )

    bot.response_finish.set()
    await asyncio.gather(*bot.response_tasks)
    assert bot.response_completions == 1


@pytest.mark.asyncio
async def test_stalled_restart_waits_with_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A watchdog-driven restart must add jitter so stalled loops don't restart as one herd."""
    bot = _FakeBot()
    original_mark = bot.mark_sync_loop_started

    def arm_and_mark() -> None:
        original_mark()
        bot._last_sync_monotonic = time.monotonic()

    bot.mark_sync_loop_started = arm_and_mark
    original_sync = bot.sync_forever

    async def sync_then_stop() -> None:
        if bot.sync_calls > 0:
            bot.running = False
            return
        await original_sync()

    bot.sync_forever = sync_then_stop

    jitter_calls: list[float] = []

    def fake_jitter() -> float:
        jitter_calls.append(0.0)
        return 0.0

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", fake_jitter)

    await sync_forever_with_restart(bot, max_retries=2)

    assert len(jitter_calls) == 1


@pytest.mark.asyncio
async def test_failed_restart_does_not_add_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ordinary sync failures keep the plain backoff without stall jitter."""
    bot = _FakeBot()

    async def fail_once() -> None:
        bot.sync_calls += 1
        if bot.sync_calls > 1:
            bot.running = False
            return
        msg = "deliberate test error"
        raise RuntimeError(msg)

    bot.sync_forever = fail_once

    jitter_calls: list[float] = []

    def fake_jitter() -> float:
        jitter_calls.append(0.0)
        return 0.0

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 5.0)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", fake_jitter)

    await sync_forever_with_restart(bot, max_retries=2)

    assert jitter_calls == []
    assert bot.prepare_for_sync_shutdown_cancel_messages == [None]


def test_stalled_restart_jitter_spreads_restarts() -> None:
    """Many stalled loops must restart over a spread window, not in one tick."""
    delays = [runtime_helpers._stalled_restart_jitter_seconds() for _ in range(27)]
    assert all(0.0 <= delay <= 10.0 for delay in delays)
    assert max(delays) - min(delays) > 1.0


@pytest.mark.asyncio
async def test_sync_forever_with_restart_retries_on_sync_restart_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watchdog-race cancellation should still reach the stalled-sync retry path."""
    bot = _FakeBot()
    watch_calls = 0

    async def sync_then_stop() -> None:
        if bot.sync_calls > 0:
            bot.running = False
            return
        await _FakeBot.sync_forever(bot)

    async def fake_watch(
        _bot: _FakeBot,
        sync_task: asyncio.Task[object],
        watchdog_cancelled_sync: asyncio.Event,
    ) -> None:
        nonlocal watch_calls
        watch_calls += 1
        if watch_calls == 1:
            msg = "Matrix sync loop stalled for test_agent"
            await asyncio.sleep(0)
            watchdog_cancelled_sync.set()
            sync_task.cancel(msg=SYNC_RESTART_CANCEL_MSG)
            with suppress(asyncio.CancelledError):
                await sync_task
            await asyncio.sleep(0)
            raise _MatrixSyncStalledError(msg)
        await sync_task

    monkeypatch.setattr(_SyncIteration, "_watch", staticmethod(fake_watch))
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", lambda: 0.0)

    bot.sync_forever = sync_then_stop

    await sync_forever_with_restart(bot, max_retries=2)

    assert watch_calls == 2
    assert bot.first_call_cancelled is True
    assert bot.first_call_cancel_args == (SYNC_RESTART_CANCEL_MSG,)
    assert bot.sync_calls == 1
    assert bot.prepare_for_sync_shutdown_calls == 1


@pytest.mark.asyncio
async def test_sync_iteration_wait_does_not_block_on_unrelated_sync_cancellation() -> None:
    """Direct sync-task cancellation should surface immediately without waiting for the watchdog."""
    bot = _FakeBot()
    watchdog_started = asyncio.Event()

    async def blocked_sync() -> None:
        await asyncio.Event().wait()

    async def sleeping_watchdog() -> None:
        watchdog_started.set()
        await asyncio.sleep(60)

    iteration = _SyncIteration(
        bot=bot,
        sync_task=asyncio.create_task(blocked_sync()),
        watchdog_task=asyncio.create_task(sleeping_watchdog()),
    )

    await asyncio.wait_for(watchdog_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    assert iteration.sync_task is not None
    iteration.sync_task.cancel(msg="external_cancel")

    with pytest.raises(asyncio.CancelledError, match="external_cancel"):
        await asyncio.wait_for(iteration.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    await iteration.cancel()


@pytest.mark.asyncio
async def test_is_sync_restart_cancel_checks_cancel_message() -> None:
    """The restart helper should only match the dedicated cancel message."""
    assert is_sync_restart_cancel(asyncio.CancelledError(SYNC_RESTART_CANCEL_MSG)) is True
    assert is_sync_restart_cancel(asyncio.CancelledError()) is False


@pytest.mark.asyncio
async def test_classify_cancel_source_user_stop() -> None:
    """User-stop cancellations should keep their dedicated provenance."""
    assert classify_cancel_source(asyncio.CancelledError(USER_STOP_CANCEL_MSG)) == "user_stop"


@pytest.mark.asyncio
async def test_classify_cancel_source_sync_restart() -> None:
    """Sync-restart cancellations should keep their dedicated provenance."""
    assert classify_cancel_source(asyncio.CancelledError(SYNC_RESTART_CANCEL_MSG)) == "sync_restart"


@pytest.mark.asyncio
async def test_classify_cancel_source_unknown_returns_interrupted() -> None:
    """Untagged cancellations should surface as generic interruptions."""
    assert classify_cancel_source(asyncio.CancelledError()) == "interrupted"


@pytest.mark.asyncio
async def test_cancel_failure_reason_matches_cancel_source() -> None:
    """Failure reasons should stay aligned with the shared cancel provenance mapping."""
    assert cancel_failure_reason("user_stop") == "cancelled_by_user"
    assert cancel_failure_reason("sync_restart") == "sync_restart_cancelled"
    assert cancel_failure_reason("interrupted") == "interrupted"


def test_cancel_message_for_source() -> None:
    """Task-cancel sources should map to canonical asyncio cancel messages."""
    assert cancel_message_for_source("sync_restart") == SYNC_RESTART_CANCEL_MSG
    assert cancel_message_for_source("user_stop") == USER_STOP_CANCEL_MSG
    assert cancel_message_for_source(None) is None


def test_restart_shutdown_carries_sync_restart_provenance() -> None:
    """Restarted entities should use sync-restart cancellation provenance."""
    assert SYNC_RESTART_SHUTDOWN.stop_reason == "restart"
    assert SYNC_RESTART_SHUTDOWN.cancel_source == "sync_restart"


def test_entity_removed_shutdown_has_no_restart_provenance() -> None:
    """Removed entities should not look like sync restarts."""
    assert ENTITY_REMOVED_SHUTDOWN.stop_reason == "entity_removed"
    assert ENTITY_REMOVED_SHUTDOWN.cancel_source is None


def test_generic_shutdown_has_no_restart_provenance() -> None:
    """Generic shutdown should not carry a stop reason or cancellation source."""
    assert RuntimeShutdownIntent(stop_reason=None, cancel_source=None) == GENERIC_SHUTDOWN


def test_orderly_shutdown_preserves_public_stop_reason() -> None:
    """Orderly process shutdown should keep lifecycle hook metadata without cancellation provenance."""
    assert RuntimeShutdownIntent(stop_reason="shutdown", cancel_source=None) == ORDERLY_SHUTDOWN


@pytest.mark.parametrize(
    ("cancel_error", "expected_method", "expected_message"),
    [
        (asyncio.CancelledError(USER_STOP_CANCEL_MSG), "info", "Response cancelled by user"),
        (asyncio.CancelledError(SYNC_RESTART_CANCEL_MSG), "info", "Response interrupted by sync restart"),
        (asyncio.CancelledError("other"), "warning", "Response interrupted — traceback for diagnosis"),
    ],
)
def test_log_cancelled_response_preserves_caller_messages_and_traceback(
    cancel_error: asyncio.CancelledError,
    expected_method: str,
    expected_message: str,
) -> None:
    """Cancellation logging should preserve provenance-specific text and traceback details."""
    logger = MagicMock()

    log_cancelled_response(
        logger,
        exc=cancel_error,
        message_id="$event",
        restart_message="Response interrupted by sync restart",
        user_stop_message="Response cancelled by user",
        interrupted_message="Response interrupted — traceback for diagnosis",
    )

    log_method = getattr(logger, expected_method)
    log_method.assert_called_once()
    log_call = log_method.call_args
    assert log_call.args == (expected_message,)
    assert log_call.kwargs["message_id"] == "$event"
    if expected_method == "warning":
        assert log_call.kwargs["exc_info"] == (
            type(cancel_error),
            cancel_error,
            cancel_error.__traceback__,
        )
    else:
        assert "exc_info" not in log_call.kwargs


def test_log_cancelled_response_source_logs_user_stop_without_traceback() -> None:
    """Resolved user-stop provenance should remain an expected info-level cancellation."""
    logger = MagicMock()

    log_cancelled_response_source(
        logger,
        cancel_source="user_stop",
        message_id="$event",
        restart_message="Response interrupted by sync restart",
        user_stop_message="Response cancelled by user",
        interrupted_message="Response interrupted — traceback for diagnosis",
        exc_info=True,
    )

    logger.info.assert_called_once_with("Response cancelled by user", message_id="$event")
    logger.warning.assert_not_called()


def test_log_cancelled_response_source_logs_interrupted_with_traceback() -> None:
    """Resolved generic interruptions should keep diagnostic traceback details."""
    logger = MagicMock()
    cancel_error = asyncio.CancelledError("other")
    exc_info = (type(cancel_error), cancel_error, cancel_error.__traceback__)

    log_cancelled_response_source(
        logger,
        cancel_source="interrupted",
        message_id="$event",
        restart_message="Response interrupted by sync restart",
        user_stop_message="Response cancelled by user",
        interrupted_message="Response interrupted — traceback for diagnosis",
        exc_info=exc_info,
    )

    logger.warning.assert_called_once_with(
        "Response interrupted — traceback for diagnosis",
        message_id="$event",
        exc_info=exc_info,
    )
    logger.info.assert_not_called()


@pytest.mark.asyncio
async def test_sync_forever_with_restart_preserves_runtime_before_retry_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Receive-loop restart must not tear down response runtime before backoff."""
    bot = _FakeBot()
    bot.agent_name = ROUTER_AGENT_NAME
    call_order: list[str] = []
    call_count = 0

    async def fail_once_then_stop() -> None:
        nonlocal call_count
        bot.sync_calls += 1
        call_count += 1
        if call_count == 1:
            msg = "sync failed once"
            raise LocalProtocolError(msg)
        bot.running = False

    async def prepare_for_sync_shutdown(**_kwargs: object) -> None:
        bot.prepare_for_sync_shutdown_calls += 1
        call_order.append("prepare")

    bot.sync_forever = fail_once_then_stop
    bot.prepare_for_sync_shutdown = prepare_for_sync_shutdown

    def fake_retry_delay(*_args: object, **_kwargs: object) -> float:
        call_order.append("retry_delay")
        return 0.0

    def invalidate_agent_reply_memberships(*, reason: str) -> None:
        bot.membership_invalidations.append(reason)
        call_order.append("invalidate")

    bot.invalidate_agent_reply_memberships = invalidate_agent_reply_memberships

    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", fake_retry_delay)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 5.0)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)

    await sync_forever_with_restart(bot, max_retries=2)

    assert call_order == ["invalidate", "retry_delay", "prepare"]
    assert bot.membership_invalidations == ["sync_failure"]


@pytest.mark.asyncio
async def test_slow_first_sync_not_killed_by_watchdog(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first sync that takes >120s but <600s must NOT be cancelled."""
    bot = _FakeBot()

    # Simulate a slow first sync: after a delay, arm the watchdog clock
    # (as would happen when _on_sync_response fires).
    sync_started = asyncio.Event()

    async def slow_first_sync() -> None:
        bot.sync_calls += 1
        sync_started.set()
        # Simulate a long first sync that eventually succeeds.
        await asyncio.sleep(0.08)
        # First SyncResponse arrives — arm watchdog.
        bot._last_sync_monotonic = time.monotonic()
        # Then finish normally.
        bot.running = False

    bot.sync_forever = slow_first_sync

    # Steady-state timeout is 0.03s, but startup timeout is 0.5s.
    # The 0.08s first sync should survive.
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.03)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)

    await sync_forever_with_restart(bot, max_retries=-1)

    assert bot.first_call_cancelled is False
    assert bot.sync_calls == 1


@pytest.mark.asyncio
async def test_startup_timeout_kills_stuck_first_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """A first sync that never completes should be killed by the startup timeout."""
    bot = _FakeBot()

    async def stuck_first_sync() -> None:
        bot.sync_calls += 1
        try:
            await asyncio.Event().wait()  # Never completes
        except asyncio.CancelledError:
            bot.first_call_cancelled = True
            raise

    bot.sync_forever = stuck_first_sync

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.03)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)

    await sync_forever_with_restart(bot, max_retries=1)

    assert bot.first_call_cancelled is True


@pytest.mark.asyncio
async def test_sync_error_updates_watchdog_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """SyncError responses should keep the watchdog alive (loop is retrying, not stalled)."""
    bot = _FakeBot()
    error_callback_fired = False

    async def sync_with_errors() -> None:
        bot.sync_calls += 1
        # Simulate _on_sync_error callback updating monotonic clock.
        bot._last_sync_monotonic = time.monotonic()
        # Keep refreshing to simulate ongoing error responses.
        for _ in range(10):
            await asyncio.sleep(0.01)
            bot._last_sync_monotonic = time.monotonic()
        nonlocal error_callback_fired
        error_callback_fired = True
        bot.running = False

    bot.sync_forever = sync_with_errors

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)

    await sync_forever_with_restart(bot, max_retries=-1)

    assert error_callback_fired
    assert bot.first_call_cancelled is False


@pytest.mark.parametrize("raw", ["not-a-number", "nan", "inf", "-inf", "0", "-1"])
def test_ingestion_grace_rejects_non_finite_or_non_positive(raw: str) -> None:
    """An invalid grace must not disable the bounded backstop."""
    with pytest.raises(ValueError, match="must be a finite positive number"):
        matrix_ingestion_grace_seconds(
            _fake_runtime_paths(MINDROOM_MATRIX_INGESTION_GRACE_SECONDS=raw),
        )


@pytest.mark.parametrize("grace_seconds", [math.nan, math.inf, -math.inf, 0.0, -1.0])
def test_health_rejects_invalid_ingestion_grace(grace_seconds: float) -> None:
    """Every health caller must preserve the finite ingestion backstop."""
    with pytest.raises(ValueError, match="ingestion_grace_seconds must be a finite positive number"):
        get_matrix_sync_health_snapshot(ingestion_grace_seconds=grace_seconds)


def test_health_defers_only_bounded_recent_owned_ingestion_progress() -> None:
    """Committed Work progress keeps health live without granting immunity."""
    stale_sync_time = datetime.now(UTC) - timedelta(seconds=300)
    reset_matrix_sync_health()
    try:
        mark_matrix_sync_loop_started("draining_agent")
        mark_matrix_sync_success("draining_agent", stale_sync_time)
        mark_matrix_ingestion_progress("draining_agent", now_monotonic=100.0)
        mark_matrix_ingestion_progress("draining_agent", now_monotonic=102.0)

        healthy = get_matrix_sync_health_snapshot(
            ingestion_grace_seconds=5.0,
            now_monotonic=103.0,
        )
        past_grace = get_matrix_sync_health_snapshot(
            ingestion_grace_seconds=5.0,
            now_monotonic=106.0,
        )

        assert healthy.stale_entities == ()
        assert past_grace.stale_entities == ("draining_agent",)
    finally:
        reset_matrix_sync_health()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("progress_kind", "progress_times", "expected_report_times"),
    [
        (None, (), [90.0, 180.0, 270.0]),
        ("ingestion", (80, 160, 240), [330.0]),
        ("sync", (80, 160, 240), [330.0]),
        ("ingestion", (60, 120, 180, 240, 300), []),
        ("sync", (60, 120, 180, 240, 300), []),
    ],
)
async def test_watchdog_reports_sustained_stalls_during_startup_grace(
    monkeypatch: pytest.MonkeyPatch,
    progress_kind: str | None,
    progress_times: tuple[int, ...],
    expected_report_times: list[float],
) -> None:
    """Startup grace permits bounded diagnostics without cancelling sync."""
    bot = _FakeBot()
    bot._durable_ingestion_progress_generation = 0
    now = 0.0
    last_sync: float | None = None
    report_times: list[float] = []

    async def advance_before_poll(delay: float) -> None:
        nonlocal now, last_sync
        assert delay == 5.0
        now += delay
        if now in progress_times:
            if progress_kind == "ingestion":
                assert bot._durable_ingestion_progress_generation is not None
                bot._durable_ingestion_progress_generation += 1
            else:
                last_sync = now
        if now >= 350.0:
            bot.running = False

    def record_log(_logger: object, _method: str, event: dict[str, object]) -> dict[str, object]:
        if event.get("event") == "matrix_sync_stall_diagnostics":
            report_times.append(now)
        return event

    monkeypatch.setattr(runtime_helpers, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(bot, "seconds_since_last_sync_activity", lambda: None if last_sync is None else now - last_sync)
    sync_task = asyncio.create_task(bot.sync_forever(), name="matrix_sync_test_agent")
    watchdog_cancelled_sync = asyncio.Event()
    reset_matrix_sync_health()
    try:
        await asyncio.sleep(0)
        monkeypatch.setattr(runtime_helpers.asyncio, "sleep", advance_before_poll)
        with capture_logs(processors=[record_log]) as logs:
            await _SyncIteration._watch(bot, sync_task, watchdog_cancelled_sync)
        assert report_times == expected_report_times
        diagnostics = [event for event in logs if event["event"] == "matrix_sync_stall_diagnostics"]
        for event in diagnostics:
            assert event["agent"] == "test_agent"
            assert event["no_progress_seconds"] >= 90.0
            assert event["generation"] == (len(progress_times) if progress_kind == "ingestion" else 0)
            assert event["snapshots"][0]["task_name"] == "matrix_sync_test_agent"
            assert event["sync_age"] == (90.0 if progress_kind == "sync" else None)
        assert not watchdog_cancelled_sync.is_set()
        assert not sync_task.done()
        assert not sync_task.cancelling()
    finally:
        sync_task.cancel()
        await asyncio.gather(sync_task, return_exceptions=True)
        reset_matrix_sync_health()


@pytest.mark.asyncio
async def test_watchdog_defers_while_owned_ingestion_commits_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Committed batches may keep ingestion alive beyond the ordinary sync timeout."""
    bot = _FakeBot(MINDROOM_MATRIX_INGESTION_GRACE_SECONDS="1")
    bot._durable_ingestion_progress_generation = 0
    now = 100.0
    generations = iter(range(1, 11))

    async def commit_before_watchdog_poll(_delay: float) -> None:
        nonlocal now
        generation = next(generations, None)
        if generation is None:
            bot.running = False
            return
        now = 100.0 + generation / 100
        bot._durable_ingestion_progress_generation = generation

    monkeypatch.setattr(bot, "seconds_since_last_sync_activity", lambda: now - 100.0)
    monkeypatch.setattr(runtime_helpers, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(
        runtime_helpers,
        "mark_matrix_ingestion_progress",
        lambda name: mark_matrix_ingestion_progress(name, now_monotonic=now),
    )
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.02)

    reset_matrix_sync_health()
    sync_task = asyncio.create_task(bot.sync_forever())
    watchdog_cancelled_sync = asyncio.Event()
    try:
        await asyncio.sleep(0)
        monkeypatch.setattr(runtime_helpers.asyncio, "sleep", commit_before_watchdog_poll)
        await _SyncIteration._watch(bot, sync_task, watchdog_cancelled_sync)
        progress = runtime_helpers.get_matrix_ingestion_progress(bot.agent_name)
        assert progress is not None
        assert progress.started_monotonic == 100.01
        assert progress.advanced_monotonic == 100.10
        assert bot.seconds_since_last_sync_activity() == pytest.approx(0.1)
        assert not watchdog_cancelled_sync.is_set()
        assert not sync_task.done()
        assert not sync_task.cancelling()
        assert bot.first_call_cancelled is False
        assert bot.sync_calls == 1
    finally:
        sync_task.cancel()
        await asyncio.gather(sync_task, return_exceptions=True)
        reset_matrix_sync_health()


@pytest.mark.asyncio
async def test_watchdog_cancels_owned_ingestion_progress_past_finite_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continuous commits cannot exempt an incomplete Frame forever."""
    bot = _FakeBot(MINDROOM_MATRIX_INGESTION_GRACE_SECONDS="0.04")

    async def sync_with_unbounded_durable_progress() -> None:
        bot.sync_calls += 1
        bot._last_sync_monotonic = time.monotonic()
        bot._durable_ingestion_progress_generation = 0
        generation = 0
        try:
            while True:
                await asyncio.sleep(0.005)
                generation += 1
                bot._durable_ingestion_progress_generation = generation
        except asyncio.CancelledError:
            bot.first_call_cancelled = True
            raise

    bot.sync_forever = sync_with_unbounded_durable_progress
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.005)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", lambda: 0.0)

    reset_matrix_sync_health()
    try:
        await sync_forever_with_restart(bot, max_retries=1)
    finally:
        reset_matrix_sync_health()

    assert bot.first_call_cancelled is True
    assert bot.sync_calls == 1


@pytest.mark.asyncio
async def test_sync_iteration_wait_prioritizes_sync_failure() -> None:
    """The sync task failure should win if both child tasks finish together."""
    bot = _FakeBot()

    async def raise_sync_error() -> None:
        msg = "sync failed"
        raise RuntimeError(msg)

    async def watchdog_returns() -> None:
        return

    iteration = _SyncIteration(
        bot=bot,
        sync_task=asyncio.create_task(raise_sync_error()),
        watchdog_task=asyncio.create_task(watchdog_returns()),
    )
    await asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="sync failed"):
        await iteration.wait()

    await iteration.cancel()


@pytest.mark.asyncio
async def test_sync_iteration_cancel_logs_non_cancelled_errors() -> None:
    """Non-CancelledError exceptions should be logged, not silently swallowed."""
    bot = _FakeBot()

    async def raise_runtime_error() -> None:
        msg = "unexpected error"
        raise RuntimeError(msg)

    task = asyncio.create_task(raise_runtime_error())
    await asyncio.sleep(0)  # Let the task run

    # Should not raise — the error is logged and suppressed.
    await _SyncIteration(bot=bot, sync_task=task, watchdog_task=None).cancel()


@pytest.mark.asyncio
async def test_sync_iteration_cancel_preserves_generic_shutdown_source() -> None:
    """Generic sync cleanup must not relabel child callbacks as sync-restart cancellations."""
    bot = _FakeBot()
    cancel_args: list[tuple[object, ...]] = []

    async def blocked_sync() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            cancel_args.append(exc.args)
            raise

    task = asyncio.create_task(blocked_sync())
    await asyncio.sleep(0)

    await _SyncIteration(bot=bot, sync_task=task, watchdog_task=None).cancel(shutdown_intent=GENERIC_SHUTDOWN)

    assert cancel_args == [()]


@pytest.mark.asyncio
async def test_sync_iteration_cancel_preserves_restart_shutdown_source() -> None:
    """Restart cleanup should still mark child sync callbacks with restart provenance."""
    bot = _FakeBot()
    cancel_args: list[tuple[object, ...]] = []

    async def blocked_sync() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            cancel_args.append(exc.args)
            raise

    task = asyncio.create_task(blocked_sync())
    await asyncio.sleep(0)

    await _SyncIteration(bot=bot, sync_task=task, watchdog_task=None).cancel(shutdown_intent=SYNC_RESTART_SHUTDOWN)

    assert cancel_args == [(SYNC_RESTART_CANCEL_MSG,)]


@pytest.mark.asyncio
async def test_ingestion_frame_completion_marks_sync_success(tmp_path: Path) -> None:
    """A completed durable frame must feed the watchdog clock and first-sync lifecycle."""
    bot = _durable_response_bot(tmp_path)
    bot._first_sync_done = False

    with patch.object(
        bot,
        "_run_sync_response_side_effects",
        new=AsyncMock(),
    ):
        await _complete_frame(bot)

    assert bot.last_sync_time is not None
    assert bot._first_sync_done is True


@pytest.mark.asyncio
async def test_delivery_recovery_asks_the_outbox_on_every_sync_response(
    tmp_path: Path,
) -> None:
    """Owed answers must not wait for a restart, whatever left them owed.

    The first sync response can arrive while a room is still unrecovered, and
    nio refuses ordinary sends into one. A pass can also raise before it
    reports anything, and a live send can be refused long after the first
    sync. Each of those leaves a row unacknowledged, and a flag armed by only
    some of them loses the answers the others produced.
    """
    bot = _durable_response_bot(tmp_path)
    bot._first_sync_done = False
    outcomes = [
        RuntimeError("the first pass never reported"),
        RecoveryOutcome(recovered=0, failed=1),
        RecoveryOutcome(recovered=1, failed=0),
        RecoveryOutcome(recovered=0, failed=0),
    ]
    recover = AsyncMock(side_effect=outcomes)

    with (
        patch.object(bot, "_delivery_gateway", new=SimpleNamespace(recover_deliveries=recover)),
        patch("mindroom.bot._DELIVERY_RECOVERY_RETRY_INITIAL_DELAY_SECONDS", 0.0),
        patch("mindroom.bot._DELIVERY_RECOVERY_RETRY_MAX_DELAY_SECONDS", 0.0),
    ):
        # A pass that raises or reports an incomplete recovery retries through
        # the durable outbox before releasing the owner task.
        await bot._run_sync_response_side_effects(receipt_new=True, first_sync_response=True)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
        # And a delivery refused after every earlier pass completed is still
        # found, because the outbox is asked rather than a flag.
        await bot._run_sync_response_side_effects(receipt_new=True, first_sync_response=False)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    assert recover.await_count == len(outcomes)


@pytest.mark.asyncio
async def test_delivery_recovery_warns_after_a_send_fails_not_while_it_is_busy(tmp_path: Path) -> None:
    """Holding the live lock keeps retries armed, but only a real failure gets a warning."""
    room_id = "!room:localhost"
    event = "Deliveries still unsent after recovery"
    sending = asyncio.Event()
    release = asyncio.Event()

    async def send(*_args: object, **_kwargs: object) -> RoomSendResponse:
        if client.room_send.await_count == 1:
            sending.set()
            await release.wait()
        if client.room_send.await_count < 3:
            msg = "temporary Matrix send failure"
            raise LocalProtocolError(msg)
        return RoomSendResponse("$sent", room_id)

    with capture_logs() as logs, patch("mindroom.bot._DELIVERY_RECOVERY_RETRY_INITIAL_DELAY_SECONDS", 0.0):
        bot = _durable_response_bot(tmp_path)
        client = cast("AsyncMock", bot.client)
        client.room_send.side_effect = send
        live = asyncio.create_task(
            bot._delivery_gateway.send_text(
                SendTextRequest(
                    MessageTarget.resolve(room_id, None, None),
                    "Answer",
                    provenance=SYSTEM_OUTPUT,
                    delivery_turn_id="$answer",
                ),
            ),
        )
        try:
            await asyncio.wait_for(sending.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            bot._schedule_delivery_recovery()
            await asyncio.wait_for(bot._delivery_projection_progress.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            assert bot._delivery_recovery_task is not None
            assert not any(log["event"] == event for log in logs)
        finally:
            release.set()
            await asyncio.wait_for(live, timeout=SETTLE_TIMEOUT_SECONDS)
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    assert client.room_send.await_count == 3
    row = await bot.journal_principal().load_matrix_delivery(delivery_id="$answer", stage=DeliveryStage.FINAL)
    assert row is not None
    assert row.acknowledged_event_id == "$sent"
    (warning,) = [log for log in logs if log["event"] == event]
    assert warning["log_level"] == "warning"
    assert warning["deliveries"] == 1
    assert warning["stuck"] == [
        {"delivery_id": "$answer", "stage": "final", "room_id": room_id, "reason": "recovery_exception"},
    ]


@pytest.mark.asyncio
async def test_a_bots_first_sync_revokes_the_email_invite_a_removed_entity_left_sending_in_its_room(
    tmp_path: Path,
) -> None:
    """Once its first sync lists its rooms, a bot revokes a removed entity's link there and posts the one notice."""
    bot = _durable_response_bot(tmp_path)
    request = email_invite_store.Request("!room:localhost", None, "bob@example.com", "@bas:localhost", "retired")
    invite, _code = email_invite_store.issue_code(bot.runtime_paths, request, expiry_days=7)
    assert email_invite_store.bind_claim(bot.runtime_paths, invite.id, "@alice:localhost")
    assert email_invite_store.start_sending(bot.runtime_paths, invite.id, "@alice:localhost")
    bot.client.rooms = {"!room:localhost": MagicMock(encrypted=False)}
    notice = AsyncMock()

    with (
        patch.object(bot, "_delivery_gateway", new=SimpleNamespace(recover_deliveries=AsyncMock())),
        patch("mindroom.email_invites.receiver.send_message_result", new=notice),
    ):
        for first in (True, False):
            await bot._run_sync_response_side_effects(receipt_new=True, first_sync_response=first)
            assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    assert email_invite_store.abandon_sending(bot.runtime_paths, agent_name="retired") == []
    notice.assert_awaited_once()
    assert notice.await_args.args[:2] == (bot.client, "!room:localhost")


@pytest.mark.asyncio
async def test_delivery_recovery_drops_sync_request_context_before_transport(tmp_path: Path) -> None:
    """A detached recovery worker must not retain its spawning sync context."""
    bot = _durable_response_bot(tmp_path)
    receive_generation: ContextVar[str | None] = ContextVar("receive_generation", default=None)
    observed: list[str | None] = []

    async def recover_deliveries() -> RecoveryOutcome:
        observed.append(receive_generation.get())
        return RecoveryOutcome(recovered=0, failed=0)

    token = receive_generation.set("retired-receive-generation")
    try:
        with patch.object(bot, "_delivery_gateway", new=SimpleNamespace(recover_deliveries=recover_deliveries)):
            bot._schedule_delivery_recovery()
            assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)
    finally:
        receive_generation.reset(token)

    assert observed == [None]


@pytest.mark.asyncio
async def test_sync_response_returns_while_delivery_recovery_waits_for_the_next_response(
    tmp_path: Path,
) -> None:
    """A parked recovery pass cannot block the next receive-loop callback."""
    bot = _durable_response_bot(tmp_path)
    recovery_started = asyncio.Event()
    next_response_started = asyncio.Event()
    first_response_returned = asyncio.Event()

    async def recover_deliveries() -> RecoveryOutcome:
        recovery_started.set()
        await next_response_started.wait()
        return RecoveryOutcome(recovered=0, failed=0)

    async def drive_responses() -> None:
        await _complete_frame(bot)
        first_response_returned.set()
        next_response_started.set()
        await _complete_frame(bot, 1)

    with patch.object(
        bot,
        "_delivery_gateway",
        new=SimpleNamespace(recover_deliveries=recover_deliveries),
    ):
        driver = asyncio.create_task(drive_responses())
        try:
            await recovery_started.wait()
            await asyncio.sleep(0)
            assert first_response_returned.is_set()
        finally:
            next_response_started.set()
            await driver
            assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)


@pytest.mark.asyncio
async def test_delivery_recovery_coalesces_sync_wakes_without_overlapping_passes(
    tmp_path: Path,
) -> None:
    """Several responses during one recovery pass request one follow-up pass."""
    bot = _durable_response_bot(tmp_path)
    first_pass_started = asyncio.Event()
    allow_first_pass_finish = asyncio.Event()
    second_pass_started = asyncio.Event()
    pass_count = 0
    active_count = 0
    max_active_count = 0

    async def recover_deliveries() -> RecoveryOutcome:
        nonlocal active_count, max_active_count, pass_count
        pass_count += 1
        active_count += 1
        max_active_count = max(max_active_count, active_count)
        try:
            if pass_count == 1:
                first_pass_started.set()
                await allow_first_pass_finish.wait()
            else:
                second_pass_started.set()
            return RecoveryOutcome(recovered=0, failed=0)
        finally:
            active_count -= 1

    with patch.object(
        bot,
        "_delivery_gateway",
        new=SimpleNamespace(recover_deliveries=recover_deliveries),
    ):
        await _complete_frame(bot)
        await first_pass_started.wait()
        await _complete_frame(bot, 1)
        await _complete_frame(bot, 2)

        allow_first_pass_finish.set()
        await second_pass_started.wait()
        assert await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=bot._runtime_view)

    assert pass_count == 2
    assert max_active_count == 1


@pytest.mark.asyncio
async def test_sync_shutdown_cancels_the_owned_delivery_recovery(tmp_path: Path) -> None:
    """The existing owner drain cancels a parked delivery-recovery task."""
    bot = _durable_response_bot(tmp_path)
    recovery_started = asyncio.Event()
    recovery_cancelled = asyncio.Event()

    async def recover_deliveries() -> RecoveryOutcome:
        recovery_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            recovery_cancelled.set()
            raise

    async def expire_owner_drain(
        *,
        timeout: float | None = None,  # noqa: ASYNC109
        owner: object | None = None,
        shutdown_intent: RuntimeShutdownIntent = GENERIC_SHUTDOWN,
    ) -> bool:
        assert timeout is not None
        assert 0.0 < timeout <= SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS
        return await wait_for_background_tasks(
            timeout=0,
            owner=owner,
            shutdown_intent=shutdown_intent,
        )

    with (
        patch.object(
            bot,
            "_delivery_gateway",
            new=SimpleNamespace(recover_deliveries=recover_deliveries),
        ),
        patch("mindroom.bot.wait_for_background_tasks", new=expire_owner_drain),
    ):
        await _complete_frame(bot)
        await recovery_started.wait()
        await bot.prepare_for_sync_shutdown()

    assert recovery_cancelled.is_set()


def test_shutdown_budget_shares_one_deadline_across_two_window_drain() -> None:
    """Sequential shutdown stages consume one policy budget."""
    with patch(
        "mindroom.runtime_shutdown.time.monotonic",
        side_effect=(100.0, 102.0, 104.0, 105.0),
    ):
        budget = ShutdownBudget.start(5.0)

        assert budget.remaining_seconds() == 3.0
        assert budget.per_window_seconds(windows=2) == 0.5
        assert budget.remaining_seconds() == 0.0


@pytest.mark.asyncio
async def test_prepare_then_stop_reuses_one_total_shutdown_budget() -> None:
    """Busy cleanup stages and a later stop share one five-second deadline."""
    now = [100.0]
    background_timeouts: list[float | None] = []
    coalescing_timeouts: list[float | None] = []
    response_timeouts: list[float | None] = []

    async def wait_for_background(
        timeout: float | None = None,  # noqa: ASYNC109
        **_kwargs: object,
    ) -> bool:
        background_timeouts.append(timeout)
        if len(background_timeouts) == 1:
            now[0] += 2.0
            return True
        return False

    drain_result = SimpleNamespace(
        completed=True,
        released_reservation_count=0,
        cancelled_unready_count=0,
        failed_ready_count=0,
        dropped_ready_count=0,
        dispatch_failure_count=0,
        dispatch_cancelled_count=0,
        admission_deferred_count=0,
    )

    async def drain_coalescing(
        *,
        shutdown_budget: ShutdownBudget,
        **_kwargs: object,
    ) -> SimpleNamespace:
        coalescing_timeouts.append(shutdown_budget.remaining_seconds())
        if coalescing_timeouts[-1] > 0.0:
            now[0] += 2.0
        return drain_result

    async def drain_responses(
        *,
        cancel_after_seconds: float | None,
        **_kwargs: object,
    ) -> bool:
        response_timeouts.append(cancel_after_seconds)
        assert cancel_after_seconds is not None
        now[0] += cancel_after_seconds * 2
        return False

    bot = object.__new__(AgentBot)
    install_personal_room_shutdown_mock(bot)
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="budget",
        user_id="@mindroom_budget:localhost",
        display_name="Budget",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=None)
    bot.running = True
    bot.last_sync_time = None
    bot._last_sync_monotonic = None
    bot._first_sync_done = True
    bot._orchestrator_ready_handled = True
    bot._sync_shutdown_budget = None
    bot._delivery_recovery_wake = MagicMock()
    bot._response_runner = MagicMock(
        inbox=MagicMock(
            drain_inbox_responses=AsyncMock(side_effect=drain_responses),
            pending_inbox_response_count=0,
            incomplete_inbox_responses_recoverable=True,
        ),
        in_flight_response_count=0,
    )
    bot._coalescing_gate = MagicMock(
        drain_all=AsyncMock(side_effect=drain_coalescing),
    )
    bot._call_manager = None
    bot._journal_dispatcher = MagicMock(stop=AsyncMock())
    bot._ingestion_session = None
    bot.logger = MagicMock()

    with (
        patch("mindroom.runtime_shutdown.time.monotonic", side_effect=lambda: now[0]),
        patch("mindroom.bot.wait_for_background_tasks", side_effect=wait_for_background),
    ):
        await bot.prepare_for_sync_shutdown()
        await bot.stop()

    assert background_timeouts == [SYNC_SHUTDOWN_PREPARATION_TIMEOUT_SECONDS, 0.0, 0.0, 0.0]
    assert coalescing_timeouts == [3.0, 0.0]
    assert response_timeouts == [0.5, 0.0]


@pytest.mark.asyncio
async def test_stop_does_not_close_runtime_resources_under_live_response_owner() -> None:
    """A failed response drain cannot be followed by client/store teardown."""
    shutdown_failure = RuntimeError("response tasks did not stop within bounded cleanup")
    client = AsyncMock()
    journal_dispatcher = MagicMock(stop=AsyncMock())
    ingestion_session = MagicMock(close=AsyncMock())
    bot = object.__new__(AgentBot)
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="busy",
        user_id="@mindroom_busy:localhost",
        display_name="Busy",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=client)
    bot.running = True
    bot.last_sync_time = None
    bot._last_sync_monotonic = None
    bot._first_sync_done = True
    bot._orchestrator_ready_handled = True
    bot._call_manager = None
    bot._response_runner = MagicMock(inbox=MagicMock(pending_inbox_response_count=1))
    bot.prepare_for_sync_shutdown = AsyncMock(side_effect=shutdown_failure)
    bot.begin_process_shutdown = MagicMock()
    bot._journal_dispatcher = journal_dispatcher
    bot._ingestion_session = ingestion_session
    bot.logger = MagicMock()

    with pytest.raises(RuntimeError, match="response tasks did not stop") as raised:
        await bot.stop(shutdown_intent=ORDERLY_SHUTDOWN)

    assert raised.value is shutdown_failure
    journal_dispatcher.stop.assert_not_awaited()
    ingestion_session.close.assert_not_awaited()
    client.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_orderly_stop_defers_saturated_response_timeouts_without_tracebacks() -> None:
    """Expected response handoffs must not synchronously format one traceback per bot."""
    bots: list[AgentBot] = []
    failures: list[ResponseShutdownTimeoutError] = []
    for index in range(16):
        failure = ResponseShutdownTimeoutError(
            "response tasks did not stop within bounded cleanup",
        )
        bot = object.__new__(AgentBot)
        bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
        bot.agent_user = AgentMatrixUser(
            agent_name=f"saturated_{index:02d}",
            user_id=f"@mindroom_saturated_{index:02d}:localhost",
            display_name=f"Saturated {index:02d}",
            password=TEST_PASSWORD,
        )
        bot._runtime_view = MagicMock(client=AsyncMock())
        bot.running = True
        bot.last_sync_time = None
        bot._last_sync_monotonic = None
        bot._first_sync_done = True
        bot._orchestrator_ready_handled = True
        bot._call_manager = None
        bot._response_runner = MagicMock(inbox=MagicMock(pending_inbox_response_count=index % 3 + 1))
        bot.prepare_for_sync_shutdown = AsyncMock(side_effect=failure)
        bot.begin_process_shutdown = MagicMock()
        bot._journal_dispatcher = MagicMock(stop=AsyncMock())
        bot._ingestion_session = MagicMock(close=AsyncMock())
        bot.logger = MagicMock()
        bot.logger.exception.side_effect = AssertionError(
            "expected response timeout formatted a synchronous traceback",
        )
        bots.append(bot)
        failures.append(failure)

    results = await asyncio.gather(
        *(bot.stop(shutdown_intent=ORDERLY_SHUTDOWN) for bot in bots),
        return_exceptions=True,
    )

    assert results == failures
    for bot in bots:
        assert bot.deferred_stop_required
        bot.logger.exception.assert_not_called()
        bot.logger.warning.assert_called_once_with(
            "Deferred resource release after bounded response shutdown",
            error_type="ResponseShutdownTimeoutError",
            resource="sync shutdown preparation",
        )
        bot._journal_dispatcher.stop.assert_not_awaited()
        bot._ingestion_session.close.assert_not_awaited()
        bot._runtime_view.client.close.assert_not_awaited()


def _durable_response_bot(tmp_path: Path) -> AgentBot:
    """Build one real bot for durable sync lifecycle tests."""
    runtime_paths = test_runtime_paths(tmp_path)
    config = bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(
                    display_name="Code",
                    rooms=["!room:localhost"],
                ),
            },
            models={
                "default": ModelConfig(
                    provider="openai",
                    id="test-model",
                ),
            },
            matrix_sync=MatrixSyncConfig(),
        ),
        runtime_paths,
    )
    bot = make_test_agent_bot(
        agent_user=AgentMatrixUser(
            agent_name="code",
            password=TEST_PASSWORD,
            display_name="Code",
            user_id="@mindroom_code:localhost",
        ),
        config=config,
        runtime_paths=runtime_paths_for(config),
        rooms=["!room:localhost"],
    )
    install_runtime_journal_support(bot)
    bot.client = make_matrix_client_mock(user_id=bot.agent_user.user_id)
    bot._first_sync_done = True
    return bot


@dataclass
class _FleetSyncLog:
    """What the fleet's stand-in Matrix sync loops did, in order."""

    events: list[str] = field(default_factory=list)
    cancel_messages: dict[str, tuple[object, ...]] = field(default_factory=dict)
    tasks: list[asyncio.Task[object]] = field(default_factory=list)

    async def wait_started(self, *entity_names: str) -> None:
        """Wait until each named entity's sync loop runs, so stopping it cancels a started loop."""
        started = {f"sync:{entity_name}" for entity_name in entity_names}
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            while not started <= set(self.events):  # noqa: ASYNC110 - the fleet exposes no sync-start event
                await asyncio.sleep(0)

    async def cancel_all(self) -> None:
        """Cancel every sync loop a test left running."""
        # Let sync tasks created since the last yield start, so each one is recorded.
        await asyncio.sleep(0)
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


@pytest.fixture
def fleet_sync(monkeypatch: pytest.MonkeyPatch) -> _FleetSyncLog:
    """Replace the fleet's Matrix sync loop with one that idles until cancelled and records its cancellation."""
    log = _FleetSyncLog()

    async def idle_sync(bot: AgentBot, *, on_session_poisoned: object = None) -> None:
        del on_session_poisoned
        log.events.append(f"sync:{bot.agent_name}")
        task = asyncio.current_task()
        assert task is not None
        log.tasks.append(task)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            log.events.append(f"cancel_sync:{bot.agent_name}")
            log.cancel_messages[bot.agent_name] = exc.args
            raise

    monkeypatch.setattr(entity_fleet, "sync_forever_with_restart", idle_sync)
    return log


def _fleet_bot(entity_name: str) -> AsyncMock:
    """Build one shutdown-ready bot mock that the fleet can address by name."""
    bot = _shutdown_bot_mock()
    bot.agent_name = entity_name
    return bot


@pytest.mark.asyncio
async def test_agent_bot_stop_preserves_restart_shutdown_intent() -> None:
    """AgentBot.stop() must keep restart provenance for final drains."""
    bot = object.__new__(AgentBot)
    active_hook_registry = HookRegistry.empty()
    bot._hook_registry_state = HookRegistryState(active_hook_registry).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="test_agent",
        user_id="@mindroom_test_agent:localhost",
        display_name="Test Agent",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = BotRuntimeState(
        orchestrator=MagicMock(config=MagicMock(spec=Config), runtime_paths=_fake_runtime_paths()),
    )
    # This bot is hand-built with object.__new__, so it only has what the test
    # sets. stop() releases the journal lane, which a real bot always has.
    bot._journal_dispatcher = MagicMock(stop=AsyncMock())
    bot._reply_runtime = MagicMock()
    bot._ingestion_session = None
    bot.storage_path = Path("/nonexistent/storage")
    bot.logger = MagicMock()
    bot.prepare_for_sync_shutdown = AsyncMock()
    bot._call_manager = None
    bot._response_runner = MagicMock(inbox=MagicMock(pending_inbox_response_count=0))
    bot._response_runner.inbox.drain_inbox_responses = AsyncMock(return_value=True)
    bot._response_runner.inbox.wait_for_source_owned_inbox_responses = AsyncMock()

    await AgentBot.stop(bot, shutdown_intent=SYNC_RESTART_SHUTDOWN)

    assert bot.hook_registry is not active_hook_registry
    # Only a config reload's replacement has its successor name a config change.
    bot._reply_runtime.retire_for_config_change.assert_not_called()
    bot.prepare_for_sync_shutdown.assert_awaited_once_with(shutdown_intent=SYNC_RESTART_SHUTDOWN)
    bot._response_runner.inbox.wait_for_source_owned_inbox_responses.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_restart_stop_reports_failed_release_over_reply_drain_timeout() -> None:
    """A release that failed must not hide behind a reply that outlived the drain."""
    release_failure = RuntimeError("journal dispatcher stop failed")
    bot = object.__new__(AgentBot)
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = AgentMatrixUser(
        agent_name="test_agent",
        user_id="@mindroom_test_agent:localhost",
        display_name="Test Agent",
        password=TEST_PASSWORD,
    )
    bot._runtime_view = MagicMock(client=None)
    bot._journal_dispatcher = MagicMock(stop=AsyncMock(side_effect=release_failure))
    bot._reply_runtime = MagicMock()
    bot._ingestion_session = None
    bot.logger = MagicMock()
    bot.prepare_for_sync_shutdown = AsyncMock(side_effect=ResponseShutdownTimeoutError("reply outlived the drain"))
    bot._call_manager = None
    bot._response_runner = MagicMock(inbox=MagicMock(pending_inbox_response_count=1))
    bot._response_runner.inbox.wait_for_source_owned_inbox_responses = AsyncMock()

    with pytest.raises(RuntimeError, match="journal dispatcher stop failed") as raised:
        await AgentBot.stop(bot, shutdown_intent=SYNC_RESTART_SHUTDOWN)

    assert raised.value is release_failure
    bot._journal_dispatcher.stop.assert_awaited_once_with(shutdown_intent=SYNC_RESTART_SHUTDOWN)


@pytest.mark.asyncio
async def test_orchestrator_initialize_registers_router_and_agents_with_the_fleet(tmp_path: Path) -> None:
    """Initialization builds one fleet bot for the router and each configured agent."""
    accounts = {
        "router": AgentMatrixUser(
            agent_name="router",
            user_id="@mindroom_router:localhost",
            display_name="MindRoom",
            password=TEST_PASSWORD,
        ),
        "test_agent": AgentMatrixUser(
            agent_name="test_agent",
            user_id="@mindroom_test_agent:localhost",
            display_name="Test Agent",
            password=TEST_PASSWORD,
        ),
    }
    with (
        patch("mindroom.orchestrator.create_bot_for_entity") as mock_create_bot,
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value=accounts)),
    ):
        # Create mock bot
        mock_bot = AsyncMock()
        mock_bot.agent_name = "test_agent"
        mock_bot.matrix_id = MatrixID.parse("@mindroom_test_agent:localhost")
        mock_bot.start = AsyncMock()
        mock_bot.rooms = []
        mock_create_bot.return_value = mock_bot

        # Create config with one agent
        runtime_paths = orchestrator_runtime_paths(tmp_path)
        config = validate_config_with_runtime(
            {
                "models": {"default": {"provider": "openai", "id": "gpt-6-luna"}},
                "agents": {"test_agent": {"display_name": "Test Agent"}},
                "server_emoji": {"enabled": True},
                "background_tool_jobs": {"enabled": False},
            },
            runtime_paths,
        )

        # Create orchestrator
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config)
        assert orchestrator.runtime_paths.config_path == (tmp_path / "config.yaml").resolve()

        await orchestrator.initialize()

        assert orchestrator.fleet.names == {"router", "test_agent"}


@pytest.mark.asyncio
async def test_start_runtime_waits_for_shutdown_after_initial_sync_generation_exits(
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """A hot-reload restart of the first sync task generation must not end the service."""
    config = MagicMock(
        spec=Config,
        source_fingerprint=None,
        background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
    )
    config.agents = {"general": MagicMock()}
    _configure_mock_access(config)
    config.teams = {}
    config.mcp_servers = {}
    config.event_journal = MagicMock()
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=config)

    router_bot = _shutdown_bot_mock()
    router_bot.agent_name = "router"
    router_bot.matrix_id = MatrixID.parse("@mindroom_router:localhost")
    router_bot.running = True
    router_bot.stop = AsyncMock()
    router_bot.schedule_reply_authorized_call_reconciliation = MagicMock()
    router_bot.schedule_reply_authorized_call_revocation = MagicMock()

    general_bot = _shutdown_bot_mock()
    general_bot.agent_name = "general"
    general_bot.matrix_id = MatrixID.parse("@mindroom_general:localhost")
    general_bot.running = True
    general_bot.stop = AsyncMock()
    general_bot.schedule_reply_authorized_call_reconciliation = MagicMock()
    general_bot.schedule_reply_authorized_call_revocation = MagicMock()

    install_bots(orchestrator, {"router": router_bot, "general": general_bot})
    # The mocked config cannot resolve the Matrix account that owns the approval cards.
    orchestrator._approval_cards = MagicMock(return_value=journal_store.principal("router"))

    exited_sync_loops: set[str] = set()
    first_generation_exited = asyncio.Event()

    async def completed_sync_supervisor(bot: AgentBot, *, on_session_poisoned: object = None) -> None:
        del on_session_poisoned
        exited_sync_loops.add(bot.agent_name)
        if exited_sync_loops == {"router", "general"}:
            first_generation_exited.set()

    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
        patch.object(
            orchestrator.fleet,
            "try_start",
            new=AsyncMock(return_value=EntityStartResults(started_bots=[router_bot, general_bot])),
        ),
        patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch.object(entity_fleet, "sync_forever_with_restart", new=completed_sync_supervisor),
    ):
        runtime_task = asyncio.create_task(orchestrator._start_runtime())
        try:
            await asyncio.wait_for(orchestrator._runtime_ready_event.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(first_generation_exited.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            # Startup is over and the first generation has exited; give an early exit time to show.
            await asyncio.wait({runtime_task}, timeout=0.1)
            assert not runtime_task.done()

            await orchestrator.stop()
            await asyncio.wait_for(runtime_task, timeout=SETTLE_TIMEOUT_SECONDS)
        finally:
            if not runtime_task.done():
                runtime_task.cancel()
                with suppress(asyncio.CancelledError):
                    await runtime_task


@pytest.mark.asyncio
async def test_start_runtime_publishes_after_every_first_sync_without_waiting_for_room_setup(  # noqa: PLR0915
    tmp_path: Path,
    journal_store: EventJournalStore,
) -> None:
    """Semantic work waits for every started bot's first sync and the grant refresh, not for startup room setup."""
    config = MagicMock(
        spec=Config,
        source_fingerprint=None,
        background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
    )
    config.agents = {"general": MagicMock()}
    _configure_mock_access(config, members_of_rooms={"general": ["grant"]})
    config.teams = {}
    config.mcp_servers = {}
    config.event_journal = MagicMock()
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=config)

    router_bot = _shutdown_bot_mock()
    router_bot.agent_name = "router"
    router_bot.matrix_id = MatrixID.parse("@mindroom_router:localhost")
    router_bot.running = True
    router_bot.client = MagicMock()
    router_bot.stop = AsyncMock()
    router_bot.schedule_reply_authorized_call_reconciliation = MagicMock()
    router_bot.schedule_reply_authorized_call_revocation = MagicMock()
    router_bot.release_pending_turn_journal_replay = MagicMock()
    router_bot.first_sync_complete = False

    general_bot = _shutdown_bot_mock()
    general_bot.agent_name = "general"
    general_bot.matrix_id = MatrixID.parse("@mindroom_general:localhost")
    general_bot.running = True
    general_bot.client = MagicMock()
    general_bot.stop = AsyncMock()
    general_bot.schedule_reply_authorized_call_reconciliation = MagicMock()
    general_bot.schedule_reply_authorized_call_revocation = MagicMock()
    general_bot.release_pending_turn_journal_replay = MagicMock()
    general_bot.first_sync_complete = False

    install_bots(orchestrator, {"router": router_bot, "general": general_bot})
    # The mocked config cannot resolve the Matrix account that owns the approval cards.
    orchestrator._approval_cards = MagicMock(return_value=journal_store.principal("router"))

    setup_started = asyncio.Event()
    setup_can_finish = asyncio.Event()
    sync_started_by_entity = {
        "router": asyncio.Event(),
        "general": asyncio.Event(),
    }
    runtime_ready = asyncio.Event()
    call_order: list[str] = []

    async def blocked_setup(_: list[object]) -> None:
        call_order.append("setup_started")
        setup_started.set()
        for started in sync_started_by_entity.values():
            await started.wait()
        await setup_can_finish.wait()
        call_order.append("setup_finished")

    def start_sync(bots: list[AgentBot]) -> None:
        for bot in bots:
            call_order.append(f"sync_started:{bot.agent_name}")
            sync_started_by_entity[bot.agent_name].set()

    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
        patch.object(
            orchestrator.fleet,
            "try_start",
            new=AsyncMock(return_value=EntityStartResults(started_bots=[router_bot, general_bot])),
        ),
        patch.object(orchestrator._rooms, "setup", side_effect=blocked_setup),
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch.object(orchestrator.fleet, "start_sync", side_effect=start_sync),
        patch("mindroom.orchestrator.set_runtime_ready", side_effect=runtime_ready.set),
    ):
        runtime_task = asyncio.create_task(orchestrator._start_runtime())
        try:
            for started in sync_started_by_entity.values():
                await asyncio.wait_for(started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            assert not setup_started.is_set()
            assert not runtime_ready.is_set()
            assert orchestrator.response_admission_gate.closed

            # One bot's first frame cannot publish semantic callbacks
            # before every started bot's first frame has let the reply grants be rebuilt.
            general_bot.first_sync_complete = True
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(runtime_ready.wait(), timeout=0.2)
            router_bot.release_pending_turn_journal_replay.assert_not_called()
            general_bot.release_pending_turn_journal_replay.assert_not_called()
            assert not setup_started.is_set()
            assert orchestrator.response_admission_gate.closed

            router_bot.first_sync_complete = True
            await asyncio.wait_for(runtime_ready.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(setup_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

            assert "setup_finished" not in call_order
            router_bot.release_pending_turn_journal_replay.assert_called()
            general_bot.release_pending_turn_journal_replay.assert_called()
            assert not orchestrator.response_admission_gate.closed
        finally:
            setup_can_finish.set()
            await orchestrator.stop()
            if not runtime_task.done():
                runtime_task.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(runtime_task, timeout=SETTLE_TIMEOUT_SECONDS)


def _orchestrator_with_membership_startup_bots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_MultiAgentOrchestrator, AsyncMock, AsyncMock]:
    """Build the narrow startup runtime used by publication-ordering tests."""
    monkeypatch.setattr("mindroom.orchestration.config_lifecycle._CONFIG_RELOAD_DEBOUNCE_SECONDS", 0.0)
    config = MagicMock(
        spec=Config,
        source_fingerprint=None,
        background_tool_jobs=BackgroundToolJobsConfig(enabled=False),
    )
    config.agents = {"general": MagicMock()}
    _configure_mock_access(config, members_of_rooms={"general": ["grant"]})
    config.teams = {}
    config.mcp_servers = {}
    config.event_journal = MagicMock()
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=config)
    router_bot = _shutdown_bot_mock()
    router_bot.agent_name = "router"
    router_bot.matrix_id = MatrixID.parse("@mindroom_router:localhost")
    router_bot.running = True
    router_bot.stop = AsyncMock()
    router_bot.schedule_reply_authorized_call_reconciliation = MagicMock()
    router_bot.schedule_reply_authorized_call_revocation = MagicMock()
    general_bot = _shutdown_bot_mock()
    general_bot.agent_name = "general"
    general_bot.matrix_id = MatrixID.parse("@mindroom_general:localhost")
    general_bot.running = True
    general_bot.stop = AsyncMock()
    general_bot.schedule_reply_authorized_call_reconciliation = MagicMock()
    general_bot.schedule_reply_authorized_call_revocation = MagicMock()
    install_bots(orchestrator, {"router": router_bot, "general": general_bot})
    return orchestrator, router_bot, general_bot


@pytest.mark.asyncio
async def test_a_reload_during_startups_first_sync_wait_applies_without_reopening_admission(  # noqa: PLR0915
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup's wait holds no apply lock, so a reload applies during it; admission stays closed until startup publishes."""
    orchestrator, router_bot, general_bot = _orchestrator_with_membership_startup_bots(tmp_path, monkeypatch)
    router_bot.first_sync_complete = False
    general_bot.first_sync_complete = False
    # The mocked config cannot resolve the Matrix account that owns the approval cards.
    orchestrator._approval_cards = MagicMock(return_value=journal_store.principal("router"))
    # Normal initialization completes the passive scan before runtime startup.
    await orchestrator._tool_job_runtime.initialize()

    setup_started = asyncio.Event()
    setup_can_finish = asyncio.Event()
    router_sync_started = asyncio.Event()
    runtime_ready = asyncio.Event()
    reload_started = asyncio.Event()
    reload_can_finish = asyncio.Event()

    async def blocked_setup(_: list[object]) -> None:
        setup_started.set()
        await setup_can_finish.wait()

    def start_sync(bots: list[AgentBot]) -> None:
        if any(bot.agent_name == ROUTER_AGENT_NAME for bot in bots):
            router_sync_started.set()

    async def blocked_config_load(*_args: object, **_kwargs: object) -> ConfigLoad:
        reload_started.set()
        await reload_can_finish.wait()
        return published_config_load(orchestrator.config)

    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
        patch.object(
            orchestrator.fleet,
            "try_start",
            new=AsyncMock(return_value=EntityStartResults(started_bots=[router_bot, general_bot])),
        ),
        patch.object(orchestrator._rooms, "setup", side_effect=blocked_setup),
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch.object(orchestrator.fleet, "start_sync", side_effect=start_sync),
        patch("mindroom.orchestration.config_lifecycle.asyncio.to_thread", side_effect=blocked_config_load),
        patch("mindroom.orchestrator.set_runtime_ready", side_effect=runtime_ready.set),
    ):
        runtime_task = asyncio.create_task(orchestrator._start_runtime())
        reload_task: asyncio.Task[None] | None = None
        try:
            await asyncio.wait_for(router_sync_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            assert not setup_started.is_set()
            assert orchestrator.response_admission_gate.closed

            orchestrator.config_reload.request_reload()
            reload_task = orchestrator.config_reload._reload_task
            assert reload_task is not None
            # The reload does not wait for a bot that has not synced yet, which it may be the one to remove.
            await asyncio.wait_for(reload_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            reload_can_finish.set()
            await asyncio.wait_for(reload_task, timeout=SETTLE_TIMEOUT_SECONDS)
            assert not runtime_ready.is_set()
            assert orchestrator.response_admission_gate.closed

            router_bot.first_sync_complete = True
            general_bot.first_sync_complete = True
            await orchestrator.handle_bot_ready(router_bot)
            await asyncio.wait_for(runtime_ready.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(setup_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            setup_can_finish.set()
            await asyncio.sleep(0)
            assert not orchestrator.response_admission_gate.closed
        finally:
            setup_can_finish.set()
            reload_can_finish.set()
            await orchestrator.stop()
            if reload_task is not None and not reload_task.done():
                reload_task.cancel()
                with suppress(asyncio.CancelledError):
                    await reload_task
            if not runtime_task.done():
                runtime_task.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(runtime_task, timeout=SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
async def test_update_config_replays_cancelled_startup_maintenance_and_runs_approval_cleanup(tmp_path: Path) -> None:
    """Hot reload during startup maintenance must not lose one-shot restart cleanup."""
    current_config = Config()
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=current_config)
    new_config = Config(defaults={"enable_streaming": False})

    plan = ConfigUpdatePlan(
        new_config=new_config,
        restart=set(),
        start=set(),
        remove=set(),
        mindroom_user_changed=False,
        room_access_changed=False,
        matrix_space_changed=False,
        authorization_changed=False,
    )

    router_bot = MagicMock()
    router_bot.agent_name = "router"
    router_bot.running = True
    install_bots(orchestrator, {"router": router_bot})
    orchestrator.running = True

    maintenance_started = asyncio.Event()
    maintenance_released = asyncio.Event()
    replayed: list[tuple[list[object], object]] = []

    async def blocked_startup_maintenance() -> None:
        maintenance_started.set()
        await maintenance_released.wait()

    old_maintenance_task = asyncio.create_task(blocked_startup_maintenance())
    try:
        orchestrator._startup_maintenance.task = old_maintenance_task
        await asyncio.wait_for(maintenance_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

        def replay_startup_maintenance(bots: list[object], config: object) -> None:
            replayed.append((bots, config))

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch("mindroom.orchestration.config_lifecycle.build_config_update_plan", return_value=plan),
            patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock(return_value=set())),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator, "_refresh_running_bots", new=AsyncMock()),
            patch.object(orchestrator, "_emit_config_reloaded", new=AsyncMock()),
            patch.object(orchestrator._startup_maintenance, "start", side_effect=replay_startup_maintenance),
            patch.object(
                orchestrator._approval_recovery,
                "mark_startup_runtime_support_ready",
                new=AsyncMock(),
            ) as mark_startup_runtime_support_ready,
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is False
        assert old_maintenance_task.cancelled()
        assert replayed == [([router_bot], new_config)]
        mark_startup_runtime_support_ready.assert_awaited_once()
    finally:
        maintenance_released.set()
        if not old_maintenance_task.done():
            old_maintenance_task.cancel()
        with suppress(asyncio.CancelledError):
            await old_maintenance_task


@pytest.mark.asyncio
async def test_config_reload_during_post_readiness_room_setup_replays_it_with_live_bots(tmp_path: Path) -> None:
    """Room setup still running after readiness restarts with the bots a reload left running."""
    current_config = Config()
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=current_config)
    new_config = Config(defaults={"enable_streaming": False})
    plan = ConfigUpdatePlan(
        new_config=new_config,
        restart=set(),
        start=set(),
        remove=set(),
        mindroom_user_changed=False,
        room_access_changed=False,
        matrix_space_changed=False,
        authorization_changed=False,
    )
    router_bot = MagicMock(spec=AgentBot, running=True)
    old_bot = MagicMock(spec=AgentBot, running=True)
    new_bot = MagicMock(spec=AgentBot, running=True)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot, "general": old_bot})
    orchestrator.running = True
    orchestrator._runtime_ready_event.set()
    old_setup_started = asyncio.Event()
    setup_calls: list[list[object]] = []

    async def setup_rooms(bots: list[object]) -> None:
        setup_calls.append(list(bots))
        if old_bot in bots:
            old_setup_started.set()
            await asyncio.Event().wait()

    async def replace_general_bot(_previous_config: Config) -> None:
        # Stands in for any apply step that replaces a bot the first setup pass holds.
        old_bot.running = False
        swap_fleet_bot(orchestrator, "general", new_bot)

    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
        patch("mindroom.orchestration.config_lifecycle.build_config_update_plan", return_value=plan),
        patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock(return_value=set())),
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch.object(orchestrator, "_refresh_running_bots", side_effect=replace_general_bot),
        patch.object(orchestrator, "_emit_config_reloaded", new=AsyncMock()),
        patch.object(orchestrator._rooms, "setup", side_effect=setup_rooms),
        patch.object(orchestrator._external_trigger_runtime, "bind_if_ready"),
        patch.object(orchestrator._computer_runtime, "bind_if_ready"),
        patch.object(orchestrator._approval_recovery, "mark_startup_runtime_support_ready", new=AsyncMock()),
    ):
        orchestrator._startup_maintenance.start([router_bot, old_bot], current_config)
        first_maintenance_task = orchestrator._startup_maintenance.task
        assert first_maintenance_task is not None
        try:
            await asyncio.wait_for(old_setup_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await orchestrator.config_reload._update_config()
            replayed_task = orchestrator._startup_maintenance.task
            assert replayed_task is not None
            assert replayed_task is not first_maintenance_task
            await asyncio.wait_for(replayed_task, timeout=SETTLE_TIMEOUT_SECONDS)
        finally:
            await orchestrator._startup_maintenance.cancel()

    assert first_maintenance_task.cancelled()
    assert setup_calls == [[router_bot, old_bot], [router_bot, new_bot]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("maintenance_in_flight", "room_reconcile_fails"),
    [(False, False), (True, False), (False, True)],
    ids=["direct", "replayed_maintenance", "room_reconcile_fails"],
)
async def test_config_reload_restarting_owner_runs_orphaned_bot_cleanup_once(
    tmp_path: Path,
    maintenance_in_flight: bool,
    room_reconcile_fails: bool,
) -> None:
    """Restarting the owner in a config update cleans orphaned bots once, even if room reconciliation fails."""
    current_config = Config()
    new_config = Config(defaults={"enable_streaming": False})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=current_config)
    router_bot = MagicMock(spec=AgentBot, agent_name=ROUTER_AGENT_NAME, running=True)
    router_bot.client = MagicMock()
    install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot})
    orchestrator.running = True
    plan = ConfigUpdatePlan(new_config=new_config, restart={ROUTER_AGENT_NAME})
    blocked_task: asyncio.Task[None] | None = None
    if maintenance_in_flight:
        started = asyncio.Event()

        async def blocked() -> None:
            started.set()
            await asyncio.Event().wait()

        blocked_task = asyncio.create_task(blocked())
        orchestrator._startup_maintenance.task = blocked_task
        await asyncio.wait_for(started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    reconcile_rooms = (
        AsyncMock(side_effect=RuntimeError("room reconcile failed")) if room_reconcile_fails else AsyncMock()
    )
    try:
        with (
            patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock()),
            patch.object(orchestrator.fleet, "stop", new=AsyncMock()),
            patch.object(orchestrator.fleet, "create", new=AsyncMock()),
            patch.object(
                orchestrator.fleet,
                "start",
                new=AsyncMock(return_value=EntityStartResults(started_bots=[router_bot])),
            ),
            patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock(return_value=set())),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator, "_refresh_running_bots", new=AsyncMock()),
            patch.object(orchestrator, "_reconcile_post_update_rooms", new=reconcile_rooms),
            patch.object(orchestrator, "_emit_config_reloaded", new=AsyncMock()),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator._approval_recovery, "mark_startup_runtime_support_ready", new=AsyncMock()),
            patch("mindroom.orchestrator.cleanup_all_orphaned_bots", new=AsyncMock()) as cleanup_orphans,
        ):
            if room_reconcile_fails:
                with pytest.raises(RuntimeError, match="room reconcile failed"):
                    await orchestrator._apply_config_update_plan(current_config, plan)
            else:
                await orchestrator._apply_config_update_plan(current_config, plan)
            if maintenance_in_flight:
                replayed = orchestrator._startup_maintenance.task
                assert replayed is not None
                await asyncio.wait_for(replayed, timeout=SETTLE_TIMEOUT_SECONDS)

        cleanup_orphans.assert_awaited_once_with(router_bot.client, new_config, orchestrator.runtime_paths)
    finally:
        await orchestrator._startup_maintenance.cancel()
        if blocked_task is not None and not blocked_task.done():
            blocked_task.cancel()
            with suppress(asyncio.CancelledError):
                await blocked_task


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_new_agent_not_started_twice(tmp_path: Path, fleet_sync: _FleetSyncLog) -> None:
    """Regression: a brand-new agent must only be started once.

    A new agent once counted as both restarted and new, so a reload built two
    bots with two sync loops for the same agent, causing duplicate replies.
    """
    with (
        patch("mindroom.orchestrator.create_bot_for_entity") as mock_create_bot,
        patch(
            "mindroom.orchestrator.prepare_managed_accounts",
            new=AsyncMock(
                return_value={
                    "router": AgentMatrixUser(
                        agent_name="router",
                        user_id="@mindroom_router:localhost",
                        display_name="Router",
                        password=TEST_PASSWORD,
                    ),
                    "coach": AgentMatrixUser(
                        agent_name="coach",
                        user_id="@mindroom_coach:localhost",
                        display_name="Coach",
                        password=TEST_PASSWORD,
                    ),
                },
            ),
        ),
        patch("mindroom.orchestration.rooms.RoomSetup.setup", new=AsyncMock()),
    ):
        # --- existing orchestrator with one agent running ---
        old_config = Config(
            agents={
                "general": {
                    "display_name": "GeneralAgent",
                    "role": "General assistant",
                    "model": "default",
                    "rooms": ["lobby"],
                },
            },
            models={"default": {"provider": "openai", "id": "test-model"}},
        )
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=orchestrator_runtime_paths(tmp_path),
            api_enabled=False,
            config=old_config,
        )

        mock_existing_bot = MagicMock(spec=AgentBot)
        mock_existing_bot.running = True
        mock_existing_bot.matrix_id = MatrixID.parse("@mindroom_general:localhost")
        mock_router_bot = MagicMock(spec=AgentBot)
        mock_router_bot.running = True
        mock_router_bot.matrix_id = MatrixID.parse("@mindroom_router:localhost")
        install_bots(orchestrator, {"general": mock_existing_bot, "router": mock_router_bot})

        # --- new config adds "coach" ---
        new_config = Config(
            agents={
                "general": {
                    "display_name": "GeneralAgent",
                    "role": "General assistant",
                    "model": "default",
                    "rooms": ["lobby"],
                },
                "coach": {
                    "display_name": "Coach",
                    "role": "Personal coaching",
                    "model": "default",
                    "rooms": ["lobby", "personal"],
                },
            },
            models={"default": {"provider": "openai", "id": "test-model"}},
        )
        write_config_yaml(new_config, orchestrator.runtime_paths.config_path)

        # Mock bot creation — record every call
        created_bots: list[AsyncMock] = []

        def make_bot(
            entity_name: str,
            agent_user: AgentMatrixUser,
            *_args: object,
            **_kwargs: object,
        ) -> AsyncMock:
            bot = _fleet_bot(entity_name)
            bot.matrix_id = agent_user.matrix_id
            created_bots.append(bot)
            return bot

        mock_create_bot.side_effect = make_bot

        # --- act ---
        try:
            await orchestrator.config_reload._update_config()
        finally:
            await fleet_sync.cancel_all()

        # --- assert: create_bot_for_entity called exactly once for "coach" ---
        coach_calls = [c for c in mock_create_bot.call_args_list if c[0][0] == "coach"]
        assert len(coach_calls) == 1, (
            f"Expected create_bot_for_entity to be called once for 'coach', but was called {len(coach_calls)} times"
        )

        # Also verify only one sync loop started for coach
        assert fleet_sync.events.count("sync:coach") == 1


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_reload_replaces_restarted_entities_when_one_reply_outlives_the_drain(
    tmp_path: Path,
    fleet_sync: _FleetSyncLog,
) -> None:
    """A reply that outlives one bot's bounded restart drain must not strand the batch."""

    def agent_config(role: str) -> dict[str, object]:
        return {"display_name": role, "role": role, "model": "default", "rooms": ["lobby"]}

    models = {"default": {"provider": "openai", "id": "test-model"}}
    old_config = Config(agents={"general": agent_config("Old"), "coach": agent_config("Old")}, models=models)
    new_config = Config(agents={"general": agent_config("New"), "coach": agent_config("New")}, models=models)
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=orchestrator_runtime_paths(tmp_path),
        api_enabled=False,
        config=old_config,
    )
    write_config_yaml(new_config, orchestrator.runtime_paths.config_path)

    old_bots: dict[str, AsyncMock] = {}
    for entity_name in ("general", "coach", ROUTER_AGENT_NAME):
        bot = _fleet_bot(entity_name)
        bot.matrix_id = MatrixID.parse(f"@mindroom_{entity_name}:localhost")
        bot.schedule_reply_authorized_call_reconciliation = MagicMock()
        bot.schedule_reply_authorized_call_revocation = MagicMock()
        old_bots[entity_name] = bot
    drain_timeout = ResponseShutdownTimeoutError("1 response tasks did not stop within bounded cleanup")
    old_bots["general"].prepare_for_sync_shutdown.side_effect = drain_timeout
    old_bots["general"].stop.side_effect = drain_timeout
    install_bots(orchestrator, dict(old_bots))
    orchestrator.fleet.start_sync(cast("list[AgentBot]", list(old_bots.values())))
    await fleet_sync.wait_started(*old_bots)
    created_configs: dict[str, Config] = {}

    def make_bot(
        entity_name: str,
        agent_user: AgentMatrixUser,
        owner: _MultiAgentOrchestrator,
        **_kwargs: object,
    ) -> AsyncMock:
        bot = _fleet_bot(entity_name)
        bot.matrix_id = agent_user.matrix_id
        # A new bot reads its config from the runtime, which must already hold the reload's config.
        created_configs[entity_name] = owner.config
        return bot

    accounts = {
        name: AgentMatrixUser(
            agent_name=name,
            user_id=f"@mindroom_{name}:localhost",
            display_name=name,
            password=TEST_PASSWORD,
        )
        for name in ("general", "coach")
    }
    try:
        with (
            patch(
                "mindroom.orchestration.config_updates._get_changed_agents",
                return_value={"general", "coach"},
            ),
            patch("mindroom.orchestrator.create_bot_for_entity", side_effect=make_bot),
            patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value=accounts)),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
        ):
            await orchestrator.config_reload._apply_queued_config_reload()
        reload_cancellations = dict(fleet_sync.cancel_messages)
    finally:
        await fleet_sync.cancel_all()

    assert orchestrator.config_reload.status.status == "applied"
    old_bots["general"].stop.assert_awaited_once_with(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
    old_bots["coach"].stop.assert_awaited_once_with(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
    assert created_configs == {"general": orchestrator.config, "coach": orchestrator.config}
    assert orchestrator.config.agents["general"].role == "New"
    for entity_name in ("general", "coach"):
        assert orchestrator.agent_bots[entity_name] is not old_bots[entity_name]
        assert fleet_sync.events.count(f"sync:{entity_name}") == 2
    assert orchestrator.agent_bots[ROUTER_AGENT_NAME] is old_bots[ROUTER_AGENT_NAME]
    assert fleet_sync.events.count(f"sync:{ROUTER_AGENT_NAME}") == 1
    assert reload_cancellations == {"general": (SYNC_RESTART_CANCEL_MSG,), "coach": (SYNC_RESTART_CANCEL_MSG,)}


@pytest.mark.asyncio
async def test_orchestrator_stop_cancels_all_tasks(tmp_path: Path, fleet_sync: _FleetSyncLog) -> None:  # noqa: PLR0915
    """Test that stop() cancels all sync tasks."""
    shutdown_order = fleet_sync.events

    async def track_drain(*_args: object, owner: object, **_kwargs: object) -> None:
        shutdown_order.append("slack_drain" if owner is slack_runtime else "catalog_drain")

    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(side_effect=track_drain),
    ) as mock_wait:
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        bind_integrations(api_main.app, orchestrator.agent_bots, orchestrator.agent_reply_memberships)
        slack_runtime = bound_slack_runtime(api_main.app)

        # Create mock bots
        mock_bot1 = MagicMock(spec=AgentBot)
        mock_bot1.agent_name = "agent1"
        mock_bot1.running = True
        mock_bot2 = MagicMock(spec=AgentBot)
        mock_bot2.agent_name = "router"
        mock_bot2.running = True

        slack_bound_at_bot_shutdown: list[bool] = []

        def track_begin_shutdown() -> None:
            slack_bound_at_bot_shutdown.append(bound_slack_runtime(api_main.app) is not None)

        for mock_bot in (mock_bot1, mock_bot2):
            mock_bot.begin_process_shutdown = MagicMock(side_effect=track_begin_shutdown)
            mock_bot.pending_response_owner_count = 0
            mock_bot.pending_response_phase_counts = {}
            mock_bot.deferred_stop_phase = None
            mock_bot.deferred_stop_required = False

        async def track_source_quiesce() -> None:
            shutdown_order.append("source_quiesce")

        mock_bot1.quiesce_matrix_ingestion = AsyncMock(side_effect=track_source_quiesce)
        mock_bot2.quiesce_matrix_ingestion = AsyncMock(side_effect=track_source_quiesce)

        async def track_entity_stop(*_args: object, **_kwargs: object) -> None:
            shutdown_order.append("entity_teardown")

        mock_bot1.stop = AsyncMock(side_effect=track_entity_stop)
        mock_bot2.stop = AsyncMock(side_effect=track_entity_stop)

        install_bots(
            orchestrator,
            {
                "agent1": mock_bot1,
                "router": mock_bot2,
            },
        )
        orchestrator.fleet.start_sync([mock_bot1, mock_bot2])
        await fleet_sync.wait_started("agent1", "router")
        shutdown_order.clear()

        async def track_mcp_stop() -> None:
            shutdown_order.append("mcp_teardown")

        with patch.object(orchestrator, "_stop_mcp_manager", new=AsyncMock(side_effect=track_mcp_stop)):
            await orchestrator.stop()

        # Verify all tasks were cancelled
        assert set(fleet_sync.cancel_messages) == {"agent1", "router"}

        # Verify bots were stopped with public shutdown metadata and no restart cancellation source.
        mock_bot1.stop.assert_awaited_once_with(shutdown_intent=ORDERLY_SHUTDOWN)
        mock_bot2.stop.assert_awaited_once_with(shutdown_intent=ORDERLY_SHUTDOWN)
        mock_wait.assert_has_awaits(
            [
                call(
                    5.0,
                    owner=orchestrator._mcp_catalog_change_task_owner,
                    shutdown_intent=ORDERLY_SHUTDOWN,
                ),
                call(
                    5.0,
                    owner=orchestrator.turn_recovery.task_owner,
                    shutdown_intent=ORDERLY_SHUTDOWN,
                ),
                call(5.0, owner=slack_runtime, shutdown_intent=ORDERLY_SHUTDOWN),
            ],
        )
        assert mock_wait.await_count == 3
        # Slack events are refused before bots begin shutting down and before their deliveries drain,
        # and the drain finishes before any bot stops.
        assert slack_bound_at_bot_shutdown == [False, False]
        assert bound_slack_runtime(api_main.app) is None
        assert shutdown_order.index("slack_drain") < shutdown_order.index("entity_teardown")
        quiesce_indexes = [index for index, action in enumerate(shutdown_order) if action == "source_quiesce"]
        cancel_indexes = [index for index, action in enumerate(shutdown_order) if action.startswith("cancel_sync:")]
        assert len(quiesce_indexes) == 2
        assert len(cancel_indexes) == 2
        assert max(quiesce_indexes) < min(cancel_indexes)
        assert shutdown_order.index("catalog_drain") < shutdown_order.index("mcp_teardown")
        assert shutdown_order.index("catalog_drain") < shutdown_order.index("entity_teardown")


@pytest.mark.asyncio
async def test_stop_fences_runtime_publication_from_late_startup_room_setup(tmp_path: Path) -> None:
    """Detached startup cannot republish integrations, approvals, or job support during shutdown."""
    app = FastAPI()
    ensure_app_state(app)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
    orchestrator.running = True
    setup_entered = asyncio.Event()
    finish_setup = asyncio.Event()
    drained_slack_runtimes: list[SlackRuntime] = []
    jobs_republished = False

    async def hold_room_setup(_bots: list[AgentBot]) -> None:
        setup_entered.set()
        await finish_setup.wait()

    async def drain(_timeout: float, *, owner: object, **_kwargs: object) -> None:
        nonlocal jobs_republished
        if isinstance(owner, SlackRuntime):
            drained_slack_runtimes.append(owner)
        if owner is orchestrator._mcp_catalog_change_task_owner:
            # Approval shutdown and job quiescing are complete. Let any uncancelled startup resume now.
            finish_setup.set()
            await asyncio.wait_for(asyncio.gather(setup, return_exceptions=True), SETTLE_TIMEOUT_SECONDS)
            jobs_republished = get_background_runtime(orchestrator.runtime_paths) is not None

    with (
        patch.object(api_main, "app", app),
        patch.object(orchestrator._rooms, "setup", new=AsyncMock(side_effect=hold_room_setup)),
        patch("mindroom.orchestrator.wait_for_background_tasks", new=drain),
    ):
        orchestrator._bind_integrations()
        original_runtime = bound_slack_runtime(app)
        assert original_runtime is not None
        orchestrator._configure_approval_store_transport()
        assert get_approval_store() is not None
        bot = MagicMock(spec=AgentBot, running=True, first_sync_complete=True)
        orchestrator._startup_maintenance.start([bot], orchestrator.config)
        setup = orchestrator._startup_maintenance.task
        assert setup is not None
        try:
            await asyncio.wait_for(setup_entered.wait(), SETTLE_TIMEOUT_SECONDS)
            await orchestrator.stop()
            assert bound_slack_runtime(app) is None
            assert get_approval_store() is None
            assert not jobs_republished
            assert setup.cancelled()
            assert drained_slack_runtimes == [original_runtime]
        finally:
            await orchestrator._startup_maintenance.cancel()
            await shutdown_approval_manager()


@pytest.mark.asyncio
async def test_shutdown_step_logs_the_exact_incomplete_phase() -> None:
    """A stuck shutdown await leaves a non-sensitive exact phase boundary."""
    entered = asyncio.Event()
    release = asyncio.Event()

    async def blocked_step() -> None:
        entered.set()
        await release.wait()

    with patch("mindroom.orchestration.runtime.logger.info") as log_info:
        task = asyncio.create_task(run_shutdown_step("config_reload", blocked_step()))
        await asyncio.wait_for(entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

        log_info.assert_any_call(
            "orchestrator_shutdown_phase_started",
            shutdown_phase="config_reload",
        )
        assert (
            call(
                "orchestrator_shutdown_phase_completed",
                shutdown_phase="config_reload",
            )
            not in log_info.call_args_list
        )

        release.set()
        await task

        log_info.assert_any_call(
            "orchestrator_shutdown_phase_completed",
            shutdown_phase="config_reload",
        )


@pytest.mark.asyncio
async def test_orchestrator_stop_prioritizes_quiesce_failure_after_cleanup_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Orderly stop releases every resource before surfacing its barrier error."""
    quiesce_failure = RuntimeError("source quiesce failed")
    cleanup_failure = RuntimeError("cleanup failed")
    bot = _fleet_bot("agent1")
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock(side_effect=quiesce_failure)
    bot.stop = AsyncMock(side_effect=cleanup_failure)
    journal = AsyncMock()
    journal.close = AsyncMock(side_effect=asyncio.CancelledError())
    sync_started = asyncio.Event()
    sync_cancelled = asyncio.Event()

    async def sync_failing_on_cancel(_bot: AgentBot, *, on_session_poisoned: object = None) -> None:
        del on_session_poisoned
        sync_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            sync_cancelled.set()
            raise cleanup_failure from None

    monkeypatch.setattr(entity_fleet, "sync_forever_with_restart", sync_failing_on_cancel)
    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(),
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator.fleet.start_sync([cast("AgentBot", bot)])
        await asyncio.wait_for(sync_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        orchestrator._open_journal = journal

        with pytest.raises(RuntimeError, match="source quiesce failed") as raised:
            await orchestrator.stop()

    assert raised.value is quiesce_failure
    assert sync_cancelled.is_set()
    bot.stop.assert_awaited_once_with(shutdown_intent=ORDERLY_SHUTDOWN)
    journal.close.assert_awaited_once()
    assert orchestrator._open_journal is None


@pytest.mark.asyncio
async def test_orchestrator_stop_retains_shared_journal_while_response_owner_is_live(
    tmp_path: Path,
) -> None:
    """A live response owner keeps the shared journal open for its bounded unwind."""
    response_failure = ResponseShutdownTimeoutError("response still owns runtime resources")
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 1
    bot.pending_response_phase_counts = {"recovery_proof": 1}
    bot.stop = AsyncMock(side_effect=response_failure)
    journal = AsyncMock()
    journal.close = AsyncMock()

    with (
        patch(
            "mindroom.orchestrator.wait_for_background_tasks",
            new=AsyncMock(),
        ),
        patch("mindroom.orchestration.entity_fleet.logger.warning") as log_warning,
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal

        with pytest.raises(ResponseShutdownTimeoutError) as raised:
            await orchestrator.stop()

    assert raised.value is response_failure
    journal.close.assert_not_awaited()
    assert orchestrator._open_journal is journal
    log_warning.assert_any_call(
        "orchestrator_shared_journal_close_deferred",
        live_response_owner_count=1,
        pending_response_phase_counts={"recovery_proof": 1},
    )


@pytest.mark.asyncio
async def test_orchestrator_logs_response_phases_before_blocking_deferred_cleanup(
    tmp_path: Path,
) -> None:
    """A blocked deferred owner cannot hide its fixed shutdown phase snapshot."""
    response_failure = ResponseShutdownTimeoutError("response still owns runtime resources")
    deferred_started = asyncio.Event()
    release_deferred = asyncio.Event()
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 1
    bot.pending_response_phase_counts = {"response_execution": 1}
    bot.deferred_stop_required = True
    bot.stop = AsyncMock(side_effect=response_failure)

    async def finish_deferred_stop(
        *,
        shutdown_intent: RuntimeShutdownIntent,
        timeout_seconds: float,
    ) -> None:
        assert shutdown_intent is ORDERLY_SHUTDOWN
        assert timeout_seconds == 15.0
        deferred_started.set()
        await release_deferred.wait()
        bot.pending_response_owner_count = 0
        bot.pending_response_phase_counts = {}
        bot.deferred_stop_required = False

    bot.finish_deferred_stop = AsyncMock(side_effect=finish_deferred_stop)
    journal = AsyncMock()
    journal.close = AsyncMock()

    with (
        patch(
            "mindroom.orchestrator.wait_for_background_tasks",
            new=AsyncMock(),
        ),
        patch("mindroom.orchestration.entity_fleet.logger.warning") as log_warning,
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal

        stop_task = asyncio.create_task(orchestrator.stop())
        await deferred_started.wait()
        try:
            log_warning.assert_any_call(
                "orchestrator_response_shutdown_owners_pending",
                live_response_owner_count=1,
                pending_response_phase_counts={"response_execution": 1},
            )
        finally:
            release_deferred.set()
            await stop_task

    journal.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_deferred_agent_stop_exposes_each_real_resource_release_phase() -> None:
    """A blocked real release keeps one fixed deferred-stop phase observable."""
    phases = (
        "recovery_proof",
        "journal_dispatcher",
        "ingestion_session",
        "matrix_client",
    )
    gates = {phase: (asyncio.Event(), asyncio.Event()) for phase in phases}

    def gated_call(phase: str) -> Callable[..., Awaitable[None]]:
        async def gated(**_kwargs: object) -> None:
            started, release = gates[phase]
            started.set()
            await release.wait()

        return gated

    async def finish_recovery(*, timeout_seconds: float) -> bool:
        assert 0 < timeout_seconds <= 0.1
        await gated_call("recovery_proof")()
        return True

    runner = MagicMock()
    runner.inbox.finish_process_shutdown_recovery = AsyncMock(side_effect=finish_recovery)
    dispatcher = MagicMock()
    dispatcher.stop = AsyncMock(side_effect=gated_call("journal_dispatcher"))
    dispatcher.wait_stopped = AsyncMock(return_value=True)
    session = MagicMock()
    session.close = AsyncMock(side_effect=gated_call("ingestion_session"))
    client = MagicMock()
    client.close = AsyncMock(side_effect=gated_call("matrix_client"))

    bot = object.__new__(AgentBot)
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = SimpleNamespace(agent_name=ROUTER_AGENT_NAME)
    bot._deferred_stop_required = True
    bot._response_runner = runner
    bot._journal_dispatcher = dispatcher
    bot._ingestion_session = session
    bot._runtime_view = SimpleNamespace(client=client)
    bot.logger = MagicMock()

    stopping = asyncio.create_task(
        AgentBot.finish_deferred_stop(
            bot,
            shutdown_intent=ORDERLY_SHUTDOWN,
            timeout_seconds=0.1,
        ),
    )
    try:
        for phase in phases:
            started, release = gates[phase]
            await started.wait()
            assert bot.deferred_stop_phase == phase
            release.set()
        await stopping
    finally:
        for _started, release in gates.values():
            release.set()
        await asyncio.gather(stopping, return_exceptions=True)

    assert bot.deferred_stop_phase is None
    assert not bot.deferred_stop_required


@pytest.mark.asyncio
async def test_ordinary_agent_stop_exposes_real_resource_release_phase() -> None:
    """A zero-owner stop exposes its fixed release phase before deferred selection."""
    dispatcher_started = asyncio.Event()
    release_dispatcher = asyncio.Event()

    async def stop_dispatcher(**_kwargs: object) -> None:
        dispatcher_started.set()
        await release_dispatcher.wait()

    bot = object.__new__(AgentBot)
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot.agent_user = SimpleNamespace(agent_name="worker")
    bot._deferred_stop_required = False
    bot._deferred_stop_phase = None
    bot._journal_dispatcher = SimpleNamespace(stop=AsyncMock(side_effect=stop_dispatcher))
    bot._ingestion_session = None
    bot._runtime_view = SimpleNamespace(client=None)
    bot._response_runner = MagicMock()

    failures: list[BaseException] = []
    stopping = asyncio.create_task(AgentBot._release_stopped_resources(bot, failures, shutdown_intent=ORDERLY_SHUTDOWN))
    try:
        await asyncio.wait_for(dispatcher_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        assert bot.deferred_stop_phase == "journal_dispatcher"
    finally:
        release_dispatcher.set()
        await stopping

    assert bot.deferred_stop_phase is None
    assert failures == []


@pytest.mark.asyncio
async def test_deferred_agent_stop_clears_phase_after_failed_recovery_proof() -> None:
    """A terminal failed bot cannot masquerade as another bot's live phase."""
    runner = MagicMock()
    runner.inbox.finish_process_shutdown_recovery = AsyncMock(return_value=False)
    bot = object.__new__(AgentBot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot._deferred_stop_required = True
    bot._response_runner = runner

    with pytest.raises(ResponseShutdownTimeoutError):
        await AgentBot.finish_deferred_stop(
            bot,
            shutdown_intent=ORDERLY_SHUTDOWN,
            timeout_seconds=0.1,
        )

    assert bot.deferred_stop_phase is None


@pytest.mark.asyncio
async def test_shutdown_diagnostic_gather_preserves_second_cancellation() -> None:
    """A second outer cancellation of a bot-stop or deferred-release phase retains the original gather semantics."""
    child_started = asyncio.Event()
    release_child = asyncio.Event()
    child_cancelled = asyncio.Event()

    async def resistant_child() -> None:
        child_started.set()
        try:
            await release_child.wait()
        except asyncio.CancelledError:
            child_cancelled.set()
            raise

    task = asyncio.create_task(
        entity_fleet._gather_with_periodic_log(
            [],
            "orchestrator_bot_stop_pending",
            "pending_bot_stop_phase_counts",
            resistant_child(),
        ),
    )
    await child_started.wait()
    task.cancel("first")
    await asyncio.sleep(0)
    task.cancel("second")
    try:
        await asyncio.wait_for(child_cancelled.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        done, _pending = await asyncio.wait({task}, timeout=SETTLE_TIMEOUT_SECONDS)
        assert task in done
        assert child_cancelled.is_set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release_child.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_shared_shutdown_gather_keeps_child_owned_after_first_cancellation() -> None:
    """The shared gather must finish an owned child before returning cancellation."""
    child_started = asyncio.Event()
    release_child = asyncio.Event()

    async def child() -> None:
        child_started.set()
        await release_child.wait()

    gather_phase = runtime_shutdown.gather_shutdown_phase
    task = asyncio.create_task(gather_phase(child()))
    await child_started.wait()
    task.cancel("shutdown")
    await asyncio.sleep(0)
    assert not task.done()

    release_child.set()
    results, cancellation = await task

    assert results == [None]
    assert isinstance(cancellation, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_orchestrator_logs_ordinary_resource_phase_while_bot_stop_blocks(
    tmp_path: Path,
) -> None:
    """A zero-owner resource stall emits its fixed phase before bot-stop returns."""
    stop_started = asyncio.Event()
    release_stop = asyncio.Event()
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 0
    bot.pending_response_phase_counts = {}
    bot.deferred_stop_phase = None
    bot.deferred_stop_required = False

    async def stop(*, shutdown_intent: RuntimeShutdownIntent) -> None:
        assert shutdown_intent is ORDERLY_SHUTDOWN
        bot.deferred_stop_phase = "journal_dispatcher"
        stop_started.set()
        try:
            await release_stop.wait()
        finally:
            bot.deferred_stop_phase = None

    bot.stop = AsyncMock(side_effect=stop)
    journal = AsyncMock()
    journal.close = AsyncMock()

    with (
        patch(
            "mindroom.orchestrator.wait_for_background_tasks",
            new=AsyncMock(),
        ),
        patch(
            "mindroom.orchestration.entity_fleet._DEFERRED_RESPONSE_DIAGNOSTIC_INTERVAL_SECONDS",
            0.01,
        ),
        patch("mindroom.orchestration.entity_fleet.logger.warning") as log_warning,
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal

        stop_task = asyncio.create_task(orchestrator.stop())
        await stop_started.wait()
        try:
            await asyncio.sleep(0.03)
            log_warning.assert_any_call(
                "orchestrator_bot_stop_pending",
                live_response_owner_count=0,
                pending_response_phase_counts={},
                pending_bot_stop_phase_counts={"journal_dispatcher": 1},
            )
        finally:
            release_stop.set()
            await stop_task

    journal.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_orchestrator_logs_deferred_resource_phase_while_cleanup_blocks(
    tmp_path: Path,
) -> None:
    """A resource-close stall emits aggregate fixed phases before hard kill."""
    response_failure = ResponseShutdownTimeoutError("response still owns runtime resources")
    deferred_started = asyncio.Event()
    release_deferred = asyncio.Event()
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 0
    bot.pending_response_phase_counts = {}
    bot.deferred_stop_phase = "journal_dispatcher"
    bot.deferred_stop_required = True
    bot.stop = AsyncMock(side_effect=response_failure)

    async def finish_deferred_stop(
        *,
        shutdown_intent: RuntimeShutdownIntent,
        timeout_seconds: float,
    ) -> None:
        assert shutdown_intent is ORDERLY_SHUTDOWN
        assert timeout_seconds == 15.0
        deferred_started.set()
        await release_deferred.wait()
        bot.deferred_stop_phase = None
        bot.deferred_stop_required = False

    bot.finish_deferred_stop = AsyncMock(side_effect=finish_deferred_stop)
    journal = AsyncMock()
    journal.close = AsyncMock()

    with (
        patch(
            "mindroom.orchestrator.wait_for_background_tasks",
            new=AsyncMock(),
        ),
        patch(
            "mindroom.orchestration.entity_fleet._DEFERRED_RESPONSE_DIAGNOSTIC_INTERVAL_SECONDS",
            0.01,
        ),
        patch("mindroom.orchestration.entity_fleet.logger.warning") as log_warning,
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal

        stop_task = asyncio.create_task(orchestrator.stop())
        await deferred_started.wait()
        try:
            await asyncio.sleep(0.03)
            log_warning.assert_any_call(
                "orchestrator_deferred_response_owners_pending",
                live_response_owner_count=0,
                pending_response_phase_counts={},
                pending_deferred_stop_phase_counts={"journal_dispatcher": 1},
            )
        finally:
            release_deferred.set()
            await stop_task

    journal.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_orchestrator_stop_retries_response_cleanup_after_late_owner_release(
    tmp_path: Path,
) -> None:
    """A late response unwind finishes releases before the timeout is surfaced."""
    response_failure = ResponseShutdownTimeoutError("response still owns runtime resources")
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 1
    bot.deferred_stop_required = True
    owner_released = asyncio.Event()

    async def fail_bounded_stop(*, shutdown_intent: RuntimeShutdownIntent) -> None:
        assert shutdown_intent is ORDERLY_SHUTDOWN
        bot.pending_response_owner_count = 0
        asyncio.get_running_loop().call_soon(owner_released.set)
        raise response_failure

    async def finish_deferred_stop(
        *,
        shutdown_intent: RuntimeShutdownIntent,
        timeout_seconds: float,
    ) -> None:
        assert shutdown_intent is ORDERLY_SHUTDOWN
        assert timeout_seconds == 15.0
        assert bot.pending_response_owner_count == 0
        await owner_released.wait()
        bot.deferred_stop_required = False

    bot.stop = AsyncMock(side_effect=fail_bounded_stop)
    bot.finish_deferred_stop = AsyncMock(side_effect=finish_deferred_stop)
    journal = AsyncMock()
    journal.close = AsyncMock()

    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(),
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal

        await orchestrator.stop()

    bot.stop.assert_awaited_once_with(shutdown_intent=ORDERLY_SHUTDOWN)
    bot.finish_deferred_stop.assert_awaited_once_with(
        shutdown_intent=ORDERLY_SHUTDOWN,
        timeout_seconds=15.0,
    )
    journal.close.assert_awaited_once()
    assert orchestrator._open_journal is None


@pytest.mark.asyncio
async def test_deferred_agent_stop_waits_for_retained_proof_before_resources() -> None:
    """The real bot finalizer cannot release resources ahead of its proof owner."""
    runner = runner_for(MagicMock())
    response_started = asyncio.Event()
    proof_started = asyncio.Event()
    proof_cancelled = asyncio.Event()
    release_proof = asyncio.Event()

    async def interrupted_response() -> None:
        response_started.set()
        await asyncio.Event().wait()

    async def retained_proof() -> bool:
        proof_started.set()
        while not release_proof.is_set():
            try:
                await release_proof.wait()
            except asyncio.CancelledError:
                proof_cancelled.set()
        return True

    response_task = runner.inbox.track_inbox_response(
        interrupted_response(),
        name="test_deferred_agent_stop_response",
        recovery_proof_ready=retained_proof,
        room_id="!room:example.org",
    )
    await response_started.wait()
    runner.inbox.begin_process_shutdown()
    with pytest.raises(ResponseShutdownTimeoutError, match="recovery proof"):
        await runner.inbox.drain_inbox_responses(
            cancel_after_seconds=0.01,
            shutdown_intent=ORDERLY_SHUTDOWN,
        )
    await proof_started.wait()
    await proof_cancelled.wait()

    bot = object.__new__(AgentBot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot._deferred_stop_required = True
    bot._response_runner = runner
    bot._release_stopped_resources = AsyncMock()
    bot.logger = MagicMock()
    finalizing = asyncio.create_task(
        AgentBot.finish_deferred_stop(
            bot,
            shutdown_intent=ORDERLY_SHUTDOWN,
            timeout_seconds=0.1,
        ),
    )
    await asyncio.sleep(0)

    assert not finalizing.done()
    bot._release_stopped_resources.assert_not_awaited()

    release_proof.set()
    await asyncio.wait_for(finalizing, timeout=SETTLE_TIMEOUT_SECONDS)

    bot._release_stopped_resources.assert_awaited_once_with([], shutdown_intent=ORDERLY_SHUTDOWN)
    assert not bot.deferred_stop_required
    assert runner.inbox.pending_inbox_response_count == 0
    await asyncio.gather(response_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_deferred_agent_stop_replaces_settled_cancelling_proof() -> None:  # noqa: PLR0915
    """A proof cancelled by phase one must settle before phase two replaces it."""
    runner = runner_for(MagicMock())
    response_started = asyncio.Event()
    first_proof_started = asyncio.Event()
    first_proof_cancelled = asyncio.Event()
    release_first_proof = asyncio.Event()
    proof_calls = 0

    async def interrupted_response() -> None:
        response_started.set()
        await asyncio.Event().wait()

    async def retryable_proof() -> bool:
        nonlocal proof_calls
        proof_calls += 1
        if proof_calls > 1:
            return True
        first_proof_started.set()
        try:
            await release_first_proof.wait()
        except asyncio.CancelledError:
            first_proof_cancelled.set()
            await release_first_proof.wait()
            raise

    response_task = runner.inbox.track_inbox_response(
        interrupted_response(),
        name="test_deferred_agent_stop_cancelling_proof",
        recovery_proof_ready=retryable_proof,
        room_id="!room:example.org",
    )
    await response_started.wait()
    runner.inbox.begin_process_shutdown()
    with pytest.raises(ResponseShutdownTimeoutError, match="recovery proof"):
        await runner.inbox.drain_inbox_responses(
            cancel_after_seconds=0.01,
            shutdown_intent=ORDERLY_SHUTDOWN,
        )
    await first_proof_started.wait()
    await first_proof_cancelled.wait()

    bot = object.__new__(AgentBot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot._deferred_stop_required = True
    bot._response_runner = runner
    bot._release_stopped_resources = AsyncMock()
    bot.logger = MagicMock()
    deferred_ensure_called = asyncio.Event()
    original_ensure = InboxResponses._ensure_recovery_proof_task

    def observe_deferred_ensure(
        inbox_self: InboxResponses,
        response_task: asyncio.Task[None],
        ownership: _InboxResponseOwnership,
    ) -> asyncio.Task[bool]:
        deferred_ensure_called.set()
        return original_ensure(
            inbox_self,
            response_task,
            ownership,
        )

    with patch.object(
        InboxResponses,
        "_ensure_recovery_proof_task",
        new=observe_deferred_ensure,
    ):
        finalizing = asyncio.create_task(
            AgentBot.finish_deferred_stop(
                bot,
                shutdown_intent=ORDERLY_SHUTDOWN,
                timeout_seconds=0.1,
            ),
        )
        await deferred_ensure_called.wait()

        assert not finalizing.done()
        assert proof_calls == 1
        bot._release_stopped_resources.assert_not_awaited()

        release_first_proof.set()
        await asyncio.wait_for(finalizing, timeout=SETTLE_TIMEOUT_SECONDS)

    assert proof_calls == 2
    bot._release_stopped_resources.assert_awaited_once_with([], shutdown_intent=ORDERLY_SHUTDOWN)
    assert not bot.deferred_stop_required
    assert runner.inbox.pending_inbox_response_count == 0
    await asyncio.gather(response_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_orchestrator_deferred_stop_keeps_journal_open_for_resistant_owner(
    tmp_path: Path,
) -> None:
    """No shutdown deadline may close the shared journal under a live owner."""
    response_failure = ResponseShutdownTimeoutError("response still owns runtime resources")
    release_owner = asyncio.Event()
    finalizer_entered = asyncio.Event()
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 1
    bot.deferred_stop_required = True
    bot.stop = AsyncMock(side_effect=response_failure)

    async def finish_deferred_stop(
        *,
        shutdown_intent: RuntimeShutdownIntent,
        timeout_seconds: float,
    ) -> None:
        assert shutdown_intent is ORDERLY_SHUTDOWN
        assert timeout_seconds == 15.0
        finalizer_entered.set()
        await release_owner.wait()
        bot.pending_response_owner_count = 0
        bot.deferred_stop_required = False

    bot.finish_deferred_stop = AsyncMock(side_effect=finish_deferred_stop)
    journal = AsyncMock()
    journal.close = AsyncMock()
    journal.store.tool_jobs = MagicMock(return_value=AsyncMock())

    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(),
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal
        orchestrator._tool_job_runtime.config_provider = lambda: Config(
            background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
        )
        await orchestrator._tool_job_runtime.initialize()
        jobs = orchestrator._tool_job_runtime.runtime
        stopping = asyncio.create_task(orchestrator.stop())
        await finalizer_entered.wait()

        assert not stopping.done()
        journal.close.assert_not_awaited()
        assert orchestrator._tool_job_runtime.runtime is jobs

        release_owner.set()
        await stopping

    journal.close.assert_awaited_once()
    assert orchestrator._open_journal is None


@pytest.mark.asyncio
async def test_deferred_agent_stop_deadline_keeps_resources_under_live_proof() -> None:
    """The explicit finalization deadline fails without releasing live owners."""
    runner = runner_for(MagicMock())
    response_started = asyncio.Event()
    proof_started = asyncio.Event()
    release_proof = asyncio.Event()

    async def interrupted_response() -> None:
        response_started.set()
        await asyncio.Event().wait()

    async def resistant_proof() -> bool:
        proof_started.set()
        while not release_proof.is_set():
            with suppress(asyncio.CancelledError):
                await release_proof.wait()
        return True

    response_task = runner.inbox.track_inbox_response(
        interrupted_response(),
        name="test_deferred_agent_stop_deadline_response",
        recovery_proof_ready=resistant_proof,
        room_id="!room:example.org",
    )
    await response_started.wait()
    runner.inbox.begin_process_shutdown()
    with pytest.raises(ResponseShutdownTimeoutError, match="recovery proof"):
        await runner.inbox.drain_inbox_responses(
            cancel_after_seconds=0.01,
            shutdown_intent=ORDERLY_SHUTDOWN,
        )

    bot = object.__new__(AgentBot)
    bot._journal_dispatcher = MagicMock(
        spec=JournalDispatcher,
        wait_stopped=AsyncMock(return_value=True),
        pending_task_count=0,
    )
    bot._hook_registry_state = HookRegistryState(HookRegistry.empty()).lifetime()
    bot._deferred_stop_required = True
    bot._response_runner = runner
    bot._release_stopped_resources = AsyncMock()
    bot.logger = MagicMock()

    try:
        with pytest.raises(ResponseShutdownTimeoutError, match="recovery proof"):
            # Below the default finalization budget, so a stop that drops its explicit budget fails.
            await asyncio.wait_for(
                AgentBot.finish_deferred_stop(
                    bot,
                    shutdown_intent=ORDERLY_SHUTDOWN,
                    timeout_seconds=0.02,
                ),
                timeout=RESPONSE_FINALIZATION_TIMEOUT_SECONDS / 2,
            )
        assert proof_started.is_set()
        bot._release_stopped_resources.assert_not_awaited()
        assert bot.deferred_stop_required
    finally:
        release_proof.set()
        await asyncio.gather(response_task, return_exceptions=True)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_orchestrator_retains_shared_journal_for_generic_failure_until_response_owner_stops(
    tmp_path: Path,
) -> None:
    """Live ownership, not the surfaced error type, controls shared-journal close."""
    preparation_failure = RuntimeError("preparation failed before response drain")
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.pending_response_owner_count = 1
    stop_calls = 0

    async def fail_then_stop(*, shutdown_intent: RuntimeShutdownIntent) -> None:
        nonlocal stop_calls
        assert shutdown_intent is ORDERLY_SHUTDOWN
        stop_calls += 1
        if stop_calls == 1:
            raise preparation_failure
        bot.pending_response_owner_count = 0

    bot.stop = AsyncMock(side_effect=fail_then_stop)
    journal = AsyncMock()
    journal.close = AsyncMock()
    journal.store.tool_jobs = MagicMock(return_value=AsyncMock())

    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(),
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal
        orchestrator._tool_job_runtime.config_provider = lambda: Config(
            background_tool_jobs=BackgroundToolJobsConfig(enabled=True),
        )
        await orchestrator._tool_job_runtime.initialize()
        jobs = orchestrator._tool_job_runtime.runtime

        with pytest.raises(RuntimeError, match="preparation failed before response drain") as raised:
            await orchestrator.stop()

        assert raised.value is preparation_failure
        journal.close.assert_not_awaited()
        assert orchestrator._open_journal is journal
        assert orchestrator._tool_job_runtime.runtime is jobs

        await orchestrator.stop()

    journal.close.assert_awaited_once()
    assert orchestrator._open_journal is None


@pytest.mark.asyncio
async def test_orchestrator_stop_finishes_journal_close_after_cancellation(
    tmp_path: Path,
) -> None:
    """Caller cancellation cannot strand the shared journal after quiescence."""
    quiesce_failure = RuntimeError("source quiesce failed")
    close_entered = asyncio.Event()
    release_close = asyncio.Event()
    close_completed = asyncio.Event()
    bot = _shutdown_bot_mock()
    bot.running = True
    bot.quiesce_matrix_ingestion = AsyncMock(side_effect=quiesce_failure)
    bot.stop = AsyncMock()
    journal = AsyncMock()

    async def hold_close() -> None:
        close_entered.set()
        await release_close.wait()
        close_completed.set()

    journal.close = AsyncMock(side_effect=hold_close)
    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(),
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator._open_journal = journal
        stopping = asyncio.create_task(orchestrator.stop())

        await asyncio.wait_for(close_entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        stopping.cancel()
        await asyncio.sleep(0)
        release_close.set()
        with pytest.raises(RuntimeError, match="source quiesce failed") as raised:
            await stopping

    assert raised.value is quiesce_failure
    assert close_completed.is_set()
    journal.close.assert_awaited_once()
    assert orchestrator._open_journal is None


@pytest.mark.asyncio
async def test_orchestrator_stop_finishes_cleanup_after_cancellation_during_quiesce(
    tmp_path: Path,
    fleet_sync: _FleetSyncLog,
) -> None:
    """A source-barrier failure stays primary while shutdown drains cancellation."""
    quiesce_failure = RuntimeError("source quiesce failed")
    quiesce_entered = asyncio.Event()
    release_quiesce = asyncio.Event()
    bot = _fleet_bot("agent1")
    bot.running = True

    async def hold_then_fail_quiesce() -> None:
        quiesce_entered.set()
        await release_quiesce.wait()
        raise quiesce_failure

    bot.quiesce_matrix_ingestion = AsyncMock(side_effect=hold_then_fail_quiesce)
    bot.stop = AsyncMock()
    journal = AsyncMock()
    journal.close = AsyncMock()
    with patch(
        "mindroom.orchestrator.wait_for_background_tasks",
        new=AsyncMock(),
    ):
        orchestrator = _MultiAgentOrchestrator(runtime_paths=orchestrator_runtime_paths(tmp_path), config=Config())
        install_bots(orchestrator, {"agent1": bot})
        orchestrator.fleet.start_sync([cast("AgentBot", bot)])
        await fleet_sync.wait_started("agent1")
        orchestrator._open_journal = journal
        stopping = asyncio.create_task(orchestrator.stop())

        await asyncio.wait_for(quiesce_entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        stopping.cancel()
        await asyncio.sleep(0)
        release_quiesce.set()
        with pytest.raises(RuntimeError, match="source quiesce failed") as raised:
            await stopping

    assert raised.value is quiesce_failure
    assert set(fleet_sync.cancel_messages) == {"agent1"}
    bot.stop.assert_awaited_once_with(shutdown_intent=ORDERLY_SHUTDOWN)
    journal.close.assert_awaited_once()
    assert orchestrator._open_journal is None


# ---------------------------------------------------------------------------
# Fix 1: Env bypass — matrix_sync_startup_timeout_seconds uses RuntimePaths
# ---------------------------------------------------------------------------


def test_sync_startup_timeout_uses_runtime_paths() -> None:
    """The sync startup timeout must resolve via RuntimePaths, not os.environ."""
    rp = _fake_runtime_paths(MINDROOM_MATRIX_SYNC_STARTUP_TIMEOUT_SECONDS="42")
    assert matrix_sync_startup_timeout_seconds(rp) == 42.0


def test_sync_startup_timeout_default() -> None:
    """Without the env var, the default (600s) should be returned."""
    rp = _fake_runtime_paths()
    assert matrix_sync_startup_timeout_seconds(rp) == 600.0


def test_sync_startup_timeout_rejects_negative() -> None:
    """A negative value must raise ValueError."""
    rp = _fake_runtime_paths(MINDROOM_MATRIX_SYNC_STARTUP_TIMEOUT_SECONDS="-1")
    with pytest.raises(ValueError, match="must be a positive number"):
        matrix_sync_startup_timeout_seconds(rp)


# ---------------------------------------------------------------------------
# Fix 2: Coroutine leak on watchdog creation failure
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_watchdog_coroutine_closed_on_create_task_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """If asyncio.create_task raises while creating the watchdog, the coroutine must be closed."""
    bot = _FakeBot()
    call_count = 0
    original_create_task = asyncio.create_task

    def failing_create_task(*args: object, **kwargs: object) -> asyncio.Task:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            # Second create_task call (watchdog) fails
            msg = "simulated create_task failure"
            raise RuntimeError(msg)
        return original_create_task(*args, **kwargs)

    monkeypatch.setattr(asyncio, "create_task", failing_create_task)

    with pytest.raises(RuntimeError, match="simulated create_task failure"):
        _SyncIteration.start(bot)

    # No RuntimeWarning about unawaited coroutines should be produced.
    # The sync_task created by the first create_task was cancelled.


# ---------------------------------------------------------------------------
# Fix 3: Stale monotonic clock on restart
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_restart_resets_monotonic_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a watchdog-triggered restart, the new sync must get the full startup timeout.

    Regression: previously _last_sync_monotonic kept the stale value from the
    first iteration, so the watchdog immediately saw the new sync as stale.
    """
    bot = _FakeBot()

    # Track iterations: on iteration 1 stall immediately; on iteration 2 take
    # 80ms before the first callback, then complete.
    iteration = 0

    async def sync_impl() -> None:
        nonlocal iteration
        iteration += 1
        bot.sync_calls += 1
        if iteration == 1:
            # First sync stalls forever — watchdog should kill it.
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                bot.first_call_cancelled = True
                raise
        else:
            # Second sync: slow start, but within startup timeout.
            await asyncio.sleep(0.08)
            bot._last_sync_monotonic = time.monotonic()
            bot.running = False

    bot.sync_forever = sync_impl

    # Arm the monotonic clock on iteration 1 so the steady-state watchdog fires.
    original_mark = bot.mark_sync_loop_started

    def arm_and_mark() -> None:
        original_mark()
        if iteration == 0:
            bot._last_sync_monotonic = time.monotonic()

    bot.mark_sync_loop_started = arm_and_mark

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)
    monkeypatch.setattr(runtime_helpers, "_stalled_restart_jitter_seconds", lambda: 0.0)

    await sync_forever_with_restart(bot, max_retries=3)

    # First sync killed by watchdog, second sync completed normally.
    assert bot.first_call_cancelled is True
    assert iteration == 2
    assert bot.sync_calls == 2


@pytest.mark.asyncio
async def test_clean_sync_return_while_running_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A clean sync_forever return is only a shutdown if the bot stopped.

    nio can return from sync_forever without raising even though the bot is
    still marked running. The supervisor must not treat that as intentional
    shutdown, otherwise the entity stays present but stops syncing forever.
    """
    bot = _FakeBot()

    async def return_once_then_stop() -> None:
        bot.sync_calls += 1
        if bot.sync_calls == 1:
            return
        bot.running = False

    bot.sync_forever = return_once_then_stop

    retry_attempts: list[int] = []

    def fake_retry_delay(attempt: int, **_kwargs: float) -> float:
        retry_attempts.append(attempt)
        return 0.0

    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", fake_retry_delay)

    await sync_forever_with_restart(bot, max_retries=3)

    assert bot.sync_calls == 2
    assert bot.prepare_for_sync_shutdown_calls == 1
    assert bot.prepare_for_sync_shutdown_cancel_messages == [None]
    assert retry_attempts == [1]


@pytest.mark.asyncio
async def test_running_bot_logs_when_sync_retries_exhausted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry exhaustion should be visible if the bot is still logically running."""
    bot = _FakeBot()

    async def clean_return() -> None:
        bot.sync_calls += 1

    bot.sync_forever = clean_return
    logger = MagicMock()

    monkeypatch.setattr(runtime_helpers, "logger", logger)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)

    await sync_forever_with_restart(bot, max_retries=2)

    assert bot.running is True
    assert bot.sync_calls == 2
    assert bot.prepare_for_sync_shutdown_calls == 0
    logger.error.assert_called_once_with(
        "sync_loop_retries_exhausted",
        agent="test_agent",
        retry_count=2,
        max_retries=2,
        restart_reason_category="unexpected_sync_return",
    )


# ---------------------------------------------------------------------------
# R4 Fix 1: Immediate sync_forever() failure must retry, not exit cleanly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_immediate_sync_failure_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """If sync_forever() raises immediately, the loop must retry instead of breaking.

    Regression: asyncio.wait could return both tasks in `done` when sync_forever
    raises before the watchdog's first sleep.  The old code checked watchdog_task
    first, treated it as a clean stop, and broke without retrying.
    """
    bot = _FakeBot()
    call_count = 0

    async def failing_sync() -> None:
        nonlocal call_count
        bot.sync_calls += 1
        call_count += 1
        if call_count < 3:
            msg = "immediate sync failure"
            raise RuntimeError(msg)
        # Third call: stop cleanly.
        bot.running = False

    bot.sync_forever = failing_sync

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 0.5)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)

    await sync_forever_with_restart(bot, max_retries=5)

    # Must have retried (3 calls total: 2 failures + 1 clean exit).
    assert call_count == 3


# ---------------------------------------------------------------------------
# R4 Fix 2: Single sync failure must not produce duplicate cleanup logs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_failure_no_duplicate_cleanup_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single sync failure should produce exactly 1 cleanup warning, not 2+.

    Regression: _cancel_sync_iteration_tasks was called in except AND finally,
    causing the same task exception to be logged twice.
    """
    bot = _FakeBot()

    async def fail_once() -> None:
        bot.sync_calls += 1
        # Delay slightly so the watchdog task is still running (not in done).
        await asyncio.sleep(0.01)
        msg = "deliberate test error"
        raise RuntimeError(msg)

    bot.sync_forever = fail_once

    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_WATCHDOG_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(runtime_helpers, "MATRIX_SYNC_STARTUP_GRACE_SECONDS", 5.0)
    monkeypatch.setattr(runtime_helpers, "_MATRIX_SYNC_WATCHDOG_POLL_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(runtime_helpers, "retry_delay_seconds", lambda *_args, **_kwargs: 0.0)

    with capture_logs() as logs:
        await sync_forever_with_restart(bot, max_retries=1)

    cleanup_warnings = [entry for entry in logs if entry["event"] == "sync_iteration_cleanup_failed"]
    assert len(cleanup_warnings) == 1
    assert cleanup_warnings[0]["agent"] == "test_agent"
    assert cleanup_warnings[0]["exc_info"] is True
