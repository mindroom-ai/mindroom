"""Orchestrator runtime lifecycle: orchestrator_main, API server, config updates, and startup/shutdown."""

from __future__ import annotations

import asyncio
import builtins
import ipaddress
import os
import re
import signal
import socket
import ssl
import sys
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager, nullcontext, suppress
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Self, cast
from unittest.mock import ANY, AsyncMock, MagicMock, Mock, patch

import httpx
import nio
import pytest
import uvicorn
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from starlette.applications import Starlette
from structlog.testing import capture_logs

import mindroom.orchestrator as orchestrator_module
import mindroom.workers.runtime as workers_runtime_module
from mindroom import runtime_shutdown as runtime_shutdown_module
from mindroom.agent_activity.recorder import activity_enabled
from mindroom.agent_cli.session import CliAuthenticationError, CliOperationOwner
from mindroom.api import config_lifecycle as api_config_lifecycle
from mindroom.api import main as api_main
from mindroom.api.app_state import app_state as get_app_state
from mindroom.approval.manager import (
    _ApprovalStartupSweep,
    get_approval_store,
)
from mindroom.approval.tool_approval import shutdown_approval_runtime
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.bot import AgentBot
from mindroom.budgets.monitor import budget_allows_model_fallback
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.calls import CallsConfig, RealtimeCallProfile
from mindroom.config.main import Config
from mindroom.config.matrix import EventJournalConfig
from mindroom.config.models import BackgroundToolJobsConfig, ModelConfig, RouterConfig
from mindroom.constants import (
    ROUTER_AGENT_NAME,
    RuntimePaths,
    resolve_runtime_paths,
)
from mindroom.custom_tools.knowledge_graph import KnowledgeGraphTools
from mindroom.event_journal.opening import _record_opened_event_journal
from mindroom.file_locks import file_lock_is_held, release_file_lock, try_exclusive_file_lock
from mindroom.heap_probe import start_heap_tasks
from mindroom.hooks.context import AgentLifecycleContext, ConfigReloadedContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_BOT_READY
from mindroom.knowledge_graph.ingestion import KnowledgeGraphIngestionWorker
from mindroom.knowledge_graph.store import GraphitiStore, knowledge_graph_store
from mindroom.matrix import client_session
from mindroom.matrix.client_session import PermanentMatrixStartupError
from mindroom.matrix.invited_rooms_store import invited_rooms_path
from mindroom.matrix.state import MatrixState
from mindroom.matrix.users import INTERNAL_USER_ACCOUNT_KEY, AgentMatrixUser
from mindroom.orchestration import config_lifecycle as config_lifecycle_module
from mindroom.orchestration.agent_state_migration import _agent_state_migration_complete, migrate_agent_state
from mindroom.orchestration.config_updates import ConfigUpdatePlan
from mindroom.orchestration.plugin_watch import _collect_plugin_root_changes
from mindroom.orchestration.runtime import (
    STARTUP_RETRY_INITIAL_DELAY_SECONDS,
    STARTUP_RETRY_MAX_DELAY_SECONDS,
    _matrix_homeserver_startup_timeout_seconds_from_env,
    run_with_retry,
    wait_for_matrix_homeserver,
)
from mindroom.orchestrator import (
    _EmbeddedApiServerContext,
    _finish_runtime_shutdown,
    _MultiAgentOrchestrator,
    _run_api_server,
    _SignalAwareUvicornServer,
    _StagedPlugins,
    _wait_for_runtime_completion,
    _wait_for_runtime_shutdown_cleanup,
    _watch_event_journal,
    main,
)
from mindroom.reactive_triggers.dispatch import DispatchResult
from mindroom.reactive_triggers.models import (
    ReactiveTriggerRecord,
    ScriptCheckCheckpoint,
    ScriptCheckSourceSpec,
    TriggerTargetSpec,
)
from mindroom.reactive_triggers.script_check_poller import ScriptCheckTickOutcome
from mindroom.runtime_state import (
    get_api_server_address,
    get_runtime_state,
    reset_runtime_state,
    set_api_server_address,
    set_runtime_ready,
)
from mindroom.script_runs.manager import ScriptRuntimeNotReadyError
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import RUNTIME_SHUTDOWN
from mindroom.startup_errors import EventJournalLostError, MatrixSessionPoisonedError, PermanentStartupError
from mindroom.storage_format import check_storage_format
from mindroom.tailnet_ssh.links import GatewayStatus
from mindroom.tool_jobs.instances import get_background_runtime, get_execution_authorizer
from mindroom.tool_jobs.runtime import BackgroundOutcome
from mindroom.tool_system import plugins as plugins_module
from mindroom.tool_system.dedicated_threads import JOB_CALL_EXECUTOR
from mindroom.tool_system.plugins import PluginGeneration, config_plugins
from mindroom.tool_system.tool_hooks import owned_sync_tool_completion, run_sync_tool_entrypoint
from mindroom.tool_system.worker_routing import resolve_worker_key
from mindroom.workers.backend import WorkerBackendError
from mindroom.workers.backends import docker as docker_backend_module
from mindroom.workers.models import ConfiguredWorkerBackend, WorkerSpec
from mindroom.workflow_runs.limits import WorkflowLimits
from mindroom.workflow_runs.models import WorkflowRun, WorkflowRunState
from mindroom.workflow_runs.start import reserve_workflow
from tests.api.conftest import api_snapshot, publish_api_config, request_for, save_edited_config
from tests.bot_helpers import (
    AgentBotTestBase,
    _configured_team_test_config,
    _hook_plugin,
    _mock_managed_bot,
    _run_orchestrator_start_until_ready,
    _runtime_bound_config,
)
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import persist_entity_accounts
from tests.listener_helpers import record_listener_sockets, record_probe_sockets
from tests.matrix_state_helpers import save_matrix_state
from tests.runtime_fakes import openai_compat_app
from tests.runtime_fixture_helpers import bind_runtime_paths, make_matrix_client_mock, runtime_paths_for
from tests.support.approvals import initialize_approval_store_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS, TEST_PASSWORD
from tests.support.composable_graph_memory import composed_graph_config
from tests.support.config_reload import install_bots, orchestrator_runtime_paths, published_config_load, swap_fleet_bot
from tests.support.plugins import cached_plugin_module
from tests.support.turn_inputs import bound_worker_launch_config
from tests.support.turn_mocks import install_model_providers
from tests.test_docker_worker_backend import _backend, _install_health, _use_real_wait_for_ready
from tests.test_knowledge_graph_tool import FACT
from tests.test_script_run_manager import _context as _script_launch_context
from tests.tool_job_helpers import start_job


def _mock_cfg(**attributes: object) -> MagicMock:
    """Keep budget and storage policies real when the test doubles the rest of the configuration."""
    defaults = Config()
    return MagicMock(
        budgets=defaults.budgets,
        memory=defaults.memory,
        database=defaults.database,
        session_storage=defaults.session_storage,
        workflow_runs=defaults.workflow_runs,
        **attributes,
    )


def test_running_entity_client_returns_only_running_bot_clients(tmp_path: Path) -> None:
    """Only a running bot with a live client lends that client to runtime collaborators."""
    config = _runtime_bound_config(Config(), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
    running_client = AsyncMock(spec=nio.AsyncClient)

    def bot(*, running: bool, client: nio.AsyncClient | None) -> AgentBot:
        managed_bot = MagicMock(spec=AgentBot)
        managed_bot.running = running
        managed_bot.client = client
        return managed_bot

    install_bots(
        orchestrator,
        {
            "running": bot(running=True, client=running_client),
            "stopped": bot(running=False, client=AsyncMock(spec=nio.AsyncClient)),
            "clientless": bot(running=True, client=None),
        },
    )

    assert orchestrator.running_entity_client("running") is running_client
    assert orchestrator.running_entity_client("stopped") is None
    assert orchestrator.running_entity_client("clientless") is None
    assert orchestrator.running_entity_client("unknown") is None


@pytest.mark.asyncio
async def test_open_reply_event_id_reads_only_running_bots_replies(tmp_path: Path) -> None:
    """A stopped or unknown entity has no reply for another agent's tool to stop."""
    config = _runtime_bound_config(Config(), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

    def bot(*, running: bool) -> AgentBot:
        managed_bot = MagicMock(spec=AgentBot)
        managed_bot.running = running
        managed_bot.journal_principal.return_value.replies.open_event_id = AsyncMock(return_value="$reply")
        return managed_bot

    install_bots(orchestrator, {"running": bot(running=True), "stopped": bot(running=False)})

    assert await orchestrator.open_reply_event_id("running", "!room", "$thread") == "$reply"
    orchestrator.agent_bots["running"].journal_principal.return_value.replies.open_event_id.assert_awaited_once_with(
        "!room",
        "$thread",
    )
    assert await orchestrator.open_reply_event_id("stopped", "!room", "$thread") is None
    assert await orchestrator.open_reply_event_id("unknown", "!room", "$thread") is None


@pytest.mark.asyncio
async def test_redacted_event_ids_read_only_synced_running_bots(tmp_path: Path) -> None:
    """Background readers learn redactions from the agent's own bot, and wait until it is running and synced."""
    config = _runtime_bound_config(Config(), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

    def bot(*, running: bool, first_sync_complete: bool = True) -> AgentBot:
        managed_bot = MagicMock(spec=AgentBot)
        managed_bot.running = running
        managed_bot.first_sync_complete = first_sync_complete
        managed_bot.redacted_event_ids = AsyncMock(return_value=frozenset({"$a"}))
        return managed_bot

    install_bots(
        orchestrator,
        {
            "running": bot(running=True),
            "syncing": bot(running=True, first_sync_complete=False),
            "stopped": bot(running=False),
        },
    )

    assert await orchestrator.redacted_event_ids("running", "!room", ("$a", "$b")) == frozenset({"$a"})
    orchestrator.agent_bots["running"].redacted_event_ids.assert_awaited_once_with("!room", ("$a", "$b"))
    # Redactions made while it was stopped are journaled only once its first sync completes.
    assert await orchestrator.redacted_event_ids("syncing", "!room", ("$a",)) is None
    orchestrator.agent_bots["syncing"].redacted_event_ids.assert_not_awaited()
    assert await orchestrator.redacted_event_ids("stopped", "!room", ("$a",)) is None
    assert await orchestrator.redacted_event_ids("unknown", "!room", ("$a",)) is None


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    from fastapi import FastAPI

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.http_receiver import MatrixHttpTarget
    from mindroom.orchestration.entity_fleet import _FleetShutdown
    from mindroom.orchestration.script_runtime import ScriptRuntimeLifecycle
    from mindroom.reactive_triggers.store import ReactiveTriggerStore
    from mindroom.tool_jobs.runtime import ToolJobRuntime
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.workers.backend import WorkerBackend


@pytest.fixture(autouse=True)
def _isolate_primary_worker_manager_runtime() -> Iterator[None]:
    """Reopen the process-global worker runtime around final-shutdown tests."""
    workers_runtime_module.reset_primary_worker_manager()
    try:
        yield
    finally:
        workers_runtime_module.reset_primary_worker_manager()


def _retry_tasks() -> list[asyncio.Task[Any]]:
    """Return the approval startup retries still alive on this loop.

    Named tasks rather than the runtime's own handle, because the thing being
    checked is that no retry outlives the handle -- asking the handle would
    only ever confirm that it was set to None.
    """
    return [task for task in asyncio.all_tasks() if task.get_name() == "approval_startup_cleanup_retry"]


def _startup_config_loaded() -> AbstractContextManager[AsyncMock]:
    """Stand in for the first config load, which `_run_runtime` performs before it builds the orchestrator."""
    return patch("mindroom.orchestrator.load_startup_config", new=AsyncMock(return_value=Config()))


def _mock_runtime_orchestrator() -> MagicMock:
    """Create a lifecycle test double with the runtime readiness contract."""
    orchestrator = MagicMock()
    orchestrator._bind_event_journal = AsyncMock()
    orchestrator.begin_shutdown.side_effect = lambda: _MultiAgentOrchestrator.begin_shutdown(orchestrator)
    orchestrator._runtime_ready_event = asyncio.Event()
    orchestrator.wait_until_runtime_ready = orchestrator._runtime_ready_event.wait
    orchestrator.publish_desktop_shares = AsyncMock(side_effect=orchestrator.wait_until_runtime_ready)
    return orchestrator


def _serving_runtime(runtime_paths: RuntimePaths, script_runtime: object | None = None) -> _MultiAgentOrchestrator:
    """Return a runtime whose embedded API a test serves, with a stand-in background-script lifecycle when given."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=Config())
    if script_runtime is not None:
        orchestrator._script_runtime = cast("ScriptRuntimeLifecycle", script_runtime)
    return orchestrator


@contextmanager
def _mock_approval_recovery(orchestrator: _MultiAgentOrchestrator, **kwargs: object) -> Iterator[AsyncMock]:
    recovery = AsyncMock(**kwargs)
    manager = MagicMock(recover_cards_on_startup=recovery, expire_cards=AsyncMock(return_value=[]))
    with (
        patch.object(orchestrator._approval_recovery, "manager", manager),
        patch("mindroom.orchestrator.initialize_approval_store", return_value=manager),
    ):
        yield recovery


async def _await_until(condition: Callable[[], bool]) -> None:
    """Yield to the loop until a background task has done what is expected of it.

    Polled rather than signalled because the thing being waited for is a task
    the runtime owns and does not announce; the timeout is what keeps a test
    that will never be satisfied from hanging the suite.
    """
    async with asyncio.timeout(5.0):
        while not condition():  # noqa: ASYNC110 - no event exists to wait on; production owns the task
            await asyncio.sleep(0)


_HEALTH_REQUEST = b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n"


@asynccontextmanager
async def _idle_http_connection(
    host: str,
    port: int,
) -> AsyncIterator[tuple[asyncio.StreamReader, asyncio.StreamWriter]]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(_HEALTH_REQUEST)
        await writer.drain()
        async with asyncio.timeout(2):
            headers = await reader.readuntil(b"\r\n\r\n")
            assert headers.startswith(b"HTTP/1.1 200")
            length = re.search(rb"content-length: (\d+)", headers.lower())
            assert length is not None
            await reader.readexactly(int(length[1]))
        yield reader, writer
    finally:
        writer.close()
        with suppress(ConnectionError):
            await writer.wait_closed()


def _logged_errors(logs: Sequence[Mapping[str, Any]]) -> list[tuple[str, str | None, bool]]:
    """Return each error-level log as its event, its task name, and whether it carries a traceback."""
    return [
        (entry["event"], entry.get("task_name"), bool(entry.get("exc_info")))
        for entry in logs
        if entry["log_level"] == "error"
    ]


@pytest.mark.asyncio
async def test_unavailable_final_recovery_uses_retained_owner_bot(tmp_path: Path) -> None:
    """Config removal must finalize frozen success before closing the original principal."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=Config())
    continuation = MagicMock(approval_id="approval-1", entity_name="removed")
    bot = MagicMock()
    bot.journal_principal.return_value.principal_id = "removed@@removed:localhost"
    bot.recover_approval_final = AsyncMock(return_value=True)
    orchestrator.fleet.add("removed", bot)

    assert await orchestrator._recover_unavailable_final("removed@@removed:localhost", continuation)

    bot.recover_approval_final.assert_awaited_once_with("approval-1")


@pytest.mark.asyncio
async def test_unavailable_final_recovery_restores_offline_owner_account(tmp_path: Path) -> None:
    """Startup cleanup must recover FINAL debt under a removed owner's persisted Matrix principal."""
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6-astra"}},
            "router": {"model": "default"},
        },
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config)
    continuation = MagicMock(approval_id="approval-1", entity_name="removed")
    account = AgentMatrixUser(
        agent_name="removed",
        user_id="@removed:localhost",
        display_name="Removed",
        password="secret",  # noqa: S106
        device_id="DEVICE",
        access_token="token",  # noqa: S106
    )
    recovery_bot = MagicMock()
    recovery_bot.client = None
    recovery_bot.journal_principal.return_value.principal_id = "removed@@removed:localhost"
    recovery_bot.recover_approval_final = AsyncMock(return_value=True)

    with (
        patch("mindroom.orchestrator.load_agent_user", return_value=account) as load_account,
        patch("mindroom.orchestrator.AgentBot", return_value=recovery_bot) as create_recovery_bot,
    ):
        assert await orchestrator._recover_unavailable_final("removed@@removed:localhost", continuation)

    load_account.assert_called_once_with("removed", orchestrator.runtime_paths)
    create_recovery_bot.assert_called_once()
    recovery_bot.recover_approval_final.assert_awaited_once_with("approval-1")


@pytest.mark.asyncio
async def test_entity_removal_recovers_original_final_before_bot_cleanup(tmp_path: Path) -> None:
    """The original sender must remain live until unavailable-continuation recovery finishes."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=Config())
    order: list[str] = []

    sync_running = asyncio.Event()

    async def receive(_bot: object, *, on_session_poisoned: object = None) -> None:
        del on_session_poisoned
        sync_running.set()
        try:
            await asyncio.Event().wait()
        finally:
            sync_running.clear()
            order.append("cancel_sync")

    async def cleanup() -> None:
        assert sync_running.is_set(), "membership cleanup still needs the ingestion pump"
        order.append("cleanup")

    async def recover(_names: set[str]) -> set[str]:
        order.append("recover")
        return set()

    bot = MagicMock(agent_name="removed")
    bot.prepare_for_sync_shutdown = AsyncMock(side_effect=lambda **_kwargs: order.append("quiesce"))
    bot.leave_rooms = AsyncMock(side_effect=cleanup)
    bot.stop = AsyncMock(side_effect=lambda **_kwargs: order.append("stop"))
    orchestrator.fleet.add("removed", bot)
    orchestrator._approval_recovery.reconcile_removed_entities = AsyncMock(side_effect=recover)
    journal = MagicMock()
    journal.end_entity_replies = AsyncMock(side_effect=lambda *_args, **_kwargs: order.append("end_replies"))

    with (
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", side_effect=receive),
        patch.object(orchestrator, "event_journal_store", return_value=journal),
    ):
        orchestrator.fleet.start_sync([bot])
        await asyncio.wait_for(sync_running.wait(), timeout=1)
        await orchestrator.fleet.remove({"removed"})

    # With no bot left to finish them, the removed entity's replies end last.
    assert order == ["quiesce", "recover", "cleanup", "cancel_sync", "stop", "end_replies"]
    ((ends,), _kwargs) = journal.end_entity_replies.call_args
    assert ends("removed")
    assert not ends("kept")
    assert "removed" not in orchestrator.agent_bots


@pytest.mark.asyncio
async def test_a_removed_entity_leaves_its_rooms_while_the_config_naming_it_is_published(tmp_path: Path) -> None:
    """A reload removes an entity before it publishes the config without it, so a removed personal agent can still end its contacts."""
    current_config = _runtime_bound_config(Config(agents={"removed": AgentConfig(display_name="Removed")}), tmp_path)
    new_config = _runtime_bound_config(Config(), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(current_config), config=current_config)
    published_at_leave: list[Config] = []
    bot = MagicMock(agent_name="removed")
    bot.prepare_for_sync_shutdown = AsyncMock()
    bot.leave_rooms = AsyncMock(side_effect=lambda: published_at_leave.append(orchestrator.config))
    # A failing stop ends the reload before it publishes anything.
    bot.stop = AsyncMock(side_effect=RuntimeError("stop boundary"))
    orchestrator.fleet.add("removed", bot)
    orchestrator._approval_recovery.reconcile_removed_entities = AsyncMock(return_value=set())

    with pytest.raises(RuntimeError, match="stop boundary"):
        await orchestrator._apply_config_update_plan(
            current_config,
            ConfigUpdatePlan(new_config=new_config, remove=frozenset({"removed"})),
        )

    assert published_at_leave == [current_config]


@pytest.mark.asyncio
async def test_a_runtime_refuses_a_journal_another_runtime_holds(tmp_path: Path) -> None:
    """Binding succeeds, but a journal another runtime claimed stops this one before any bot exists."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=_mock_cfg())
    journal = MagicMock()
    journal.hold_exclusively = AsyncMock(return_value=False)

    with (
        patch.object(orchestrator, "event_journal_store", return_value=journal),
        patch("mindroom.orchestrator.bind_event_journal", new=AsyncMock(return_value="journal-identity")),
        pytest.raises(PermanentStartupError, match="already using this event journal"),
    ):
        await orchestrator._bind_event_journal()

    journal.hold_exclusively.assert_awaited_once_with("journal-identity")


@pytest.mark.asyncio
async def test_binding_the_journal_loads_its_paused_replies_before_any_bot_follows_them(tmp_path: Path) -> None:
    """The runtime that holds the journal loads its approval signals as it binds, before it creates a bot.

    It also follows every ended approval from then on, so each paused turn ends as its approval does.
    """
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=_mock_cfg())
    journal = MagicMock()
    journal.hold_exclusively = AsyncMock(return_value=True)
    journal.load_approval_signals = AsyncMock()

    try:
        with (
            patch.object(orchestrator, "event_journal_store", return_value=journal),
            patch("mindroom.orchestrator.bind_event_journal", new=AsyncMock(return_value="journal-identity")),
        ):
            await orchestrator._bind_event_journal()
        assert activity_enabled(runtime_paths)
        journal.load_approval_signals.assert_awaited_once_with()
        journal.approval_signals.follow_ended_approvals.assert_called_once_with(orchestrator._end_paused_turn)
        assert orchestrator.agent_bots == {}
    finally:
        await orchestrator.stop()
    assert not activity_enabled(runtime_paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_path", ["corrupt-file", "directory"])
async def test_binding_the_journal_survives_unavailable_activity_storage(tmp_path: Path, invalid_path: str) -> None:
    """Activity startup can fail without taking down the runtime's authoritative journal."""
    config = Config()
    paths = orchestrator_runtime_paths(tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=False)
    activity_path = paths.storage_root / "tracking" / "agent_activity.sqlite"
    activity_path.parent.mkdir(parents=True)
    if invalid_path == "corrupt-file":
        activity_path.write_bytes(b"not a SQLite database")
    else:
        activity_path.mkdir()

    try:
        await orchestrator._bind_event_journal()
        assert orchestrator._journal_held
        assert await orchestrator.event_journal_still_usable()
        assert orchestrator.embedded_runtime().activity_store is None
        assert not activity_enabled(paths)
    finally:
        await orchestrator.stop()


@pytest.mark.asyncio
async def test_a_runtime_that_loses_its_journal_stops() -> None:
    """Once the journal's claim lapses, another runtime could take it over, so this one shuts down."""
    orchestrator = MagicMock()
    orchestrator.event_journal_still_usable = AsyncMock(side_effect=[True, False])
    shutdown_requested = asyncio.Event()
    journal_lost = asyncio.Event()

    with patch("mindroom.orchestrator._EVENT_JOURNAL_CHECK_SECONDS", 0):
        await asyncio.wait_for(_watch_event_journal(orchestrator, shutdown_requested, journal_lost), timeout=5)

    assert shutdown_requested.is_set()
    assert journal_lost.is_set()
    assert orchestrator.event_journal_still_usable.await_count == 2


def test_orchestrator_ignores_poison_from_a_stale_bot_or_after_stopping(tmp_path: Path) -> None:
    """Only the current bot of a running orchestrator can request poison shutdown."""
    notified = MagicMock()
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=orchestrator_runtime_paths(tmp_path),
        config=Config(),
        on_session_poisoned=notified,
    )
    current = MagicMock(spec=AgentBot, agent_name="code")
    stale = MagicMock(spec=AgentBot, agent_name="code")
    install_bots(orchestrator, {"code": current})

    orchestrator.running = True
    orchestrator._handle_session_poisoned(stale)
    orchestrator.running = False
    orchestrator._handle_session_poisoned(current)
    notified.assert_not_called()

    orchestrator.running = True
    orchestrator._handle_session_poisoned(current)
    notified.assert_called_once_with("code")


@pytest.mark.asyncio
async def test_mindroom_run_publishes_its_first_config_load_before_the_api_serves_and_the_homeserver_answers(
    tmp_path: Path,
) -> None:
    """The dashboard has the config while the homeserver is unreachable, and no request precedes that load."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    homeserver_waiting = asyncio.Event()
    started_with: list[Config] = []
    served_with: list[Config | None] = []
    watched_at_start: list[frozenset[Path] | None] = []

    async def unreachable_homeserver(**_kwargs: object) -> None:
        homeserver_waiting.set()
        await asyncio.Event().wait()

    real_start = _MultiAgentOrchestrator.start

    async def recording_start(orchestrator: _MultiAgentOrchestrator) -> None:
        started_with.append(orchestrator.config)
        watched_at_start.append(orchestrator.config_reload.watched_source_files)
        await real_start(orchestrator)

    async def serving_api(*args: object, **_kwargs: object) -> None:
        # The first thing a real server does is serve, so the snapshot it sees now is what requests see.
        assert get_execution_authorizer(runtime_paths) is not None
        assert get_background_runtime(runtime_paths) is None
        served_with.append(api_config_lifecycle.require_api_state(api_main.app).snapshot.runtime_config)
        await homeserver_waiting.wait()
        assert api_config_lifecycle.require_api_state(api_main.app).snapshot.runtime_config is served_with[0]
        shutdown_requested = args[4]
        assert isinstance(shutdown_requested, asyncio.Event)
        shutdown_requested.set()
        await asyncio.Event().wait()

    async def blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    with (
        patch("mindroom.orchestrator.setup_logging"),
        patch("mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts"),
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=unreachable_homeserver),
        patch.object(_MultiAgentOrchestrator, "start", recording_start),
        patch("mindroom.orchestrator._run_api_server", side_effect=serving_api),
        patch("mindroom.orchestrator._run_auxiliary_task_forever", new=blocked_auxiliary_task),
        patch("mindroom.orchestrator._EMBEDDED_API_SHUTDOWN_GRACE_SECONDS", 0.01),
    ):
        await asyncio.wait_for(
            main(log_level="INFO", runtime_paths=runtime_paths, api=True, api_host="127.0.0.1", api_port=0),
            timeout=10,
        )

    [startup_config] = started_with
    assert served_with == [startup_config]
    assert homeserver_waiting.is_set()
    # The config watcher covers every file the first load read while startup still waits.
    assert startup_config.source_files
    assert watched_at_start == [startup_config.source_files]
    assert get_execution_authorizer(runtime_paths) is None


@pytest.mark.asyncio
async def test_v2_upgrade_serves_with_a_retryable_index_cleanup_blocker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unrelated cleanup can withhold the stamp without stopping relocation or the dashboard API."""
    reset_runtime_state()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    root = tmp_path / "data"
    paths = resolve_runtime_paths(config_path=config_path, storage_path=root, process_env={})
    stamp = root / "tracking/storage_format.json"
    old_state = root / "agents/helper/chroma/index"
    legacy_index = root / "knowledge_db/base/indexing_settings.json"
    for path, payload in ((stamp, b'{"format_version": 1}'), (old_state, b"old agent state"), (legacy_index, b"{}")):
        path.parent.mkdir(parents=True)
        path.write_bytes(payload)
    unlink = type(legacy_index).unlink

    def deny_index_cleanup(path: Path, *, missing_ok: bool = False) -> None:
        if path == legacy_index:
            msg = "cannot remove legacy index metadata"
            raise PermissionError(msg)
        unlink(path, missing_ok=missing_ok)

    async def stop_after_api_serves(**_kwargs: object) -> None:
        await _await_until(lambda: get_api_server_address() is not None)
        address = get_api_server_address()
        assert address is not None
        async with httpx.AsyncClient(trust_env=False) as client:
            health = await client.get(f"http://{address.host}:{address.port}/api/health")
        assert health.status_code == 200
        msg = "stop after serving the dashboard"
        raise PermanentStartupError(msg)

    monkeypatch.setattr(type(legacy_index), "unlink", deny_index_cleanup)
    with (
        patch("mindroom.orchestrator.setup_logging"),
        patch("mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts"),
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=stop_after_api_serves),
        pytest.raises(PermanentStartupError, match="stop after serving the dashboard"),
    ):
        await main("INFO", paths, api=True, api_host="127.0.0.1", api_port=0)

    assert _agent_state_migration_complete(root)
    assert not old_state.exists()
    assert (root / "agent_state/agents/helper/chroma/index").read_bytes() == b"old agent state"
    assert legacy_index.exists()
    assert check_storage_format(paths)[0].format_version == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup_fails", [False, True], ids=["orderly-stop", "job-stop-fails"])
async def test_a_failed_start_lets_the_dashboard_api_finish_its_own_shutdown(
    tmp_path: Path,
    *,
    cleanup_fails: bool,
) -> None:
    """A startup error stops the served dashboard API as a signal does, so the app's shutdown runs before exit.

    Cancelling the server instead skips the app's shutdown, and the process then ends with a traceback after the error.
    """
    reset_runtime_state()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})

    async def account_collision(**_kwargs: object) -> None:
        await _await_until(lambda: get_api_server_address() is not None)
        assert get_execution_authorizer(runtime_paths) is not None
        msg = "Matrix account collision"
        raise PermanentStartupError(msg)

    async def blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
        await asyncio.Event().wait()

    with (
        patch("mindroom.orchestrator.setup_logging"),
        patch("mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts"),
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=account_collision),
        patch("mindroom.orchestrator._run_auxiliary_task_forever", new=blocked_auxiliary_task),
        (
            patch("mindroom.orchestrator.ToolJobRuntimeCoordinator.stop", side_effect=RuntimeError("Job stop failed"))
            if cleanup_fails
            else nullcontext()
        ),
        # The app's lifespan calls this last, once uvicorn has delivered its shutdown.
        patch("mindroom.api.main.close_usage_export_runner") as app_shutdown_finished,
        pytest.raises(PermanentStartupError, match="Matrix account collision"),
    ):
        await asyncio.wait_for(
            main(log_level="INFO", runtime_paths=runtime_paths, api=True, api_host="127.0.0.1", api_port=0),
            timeout=10,
        )

    app_shutdown_finished.assert_called_once_with(api_main.app)
    assert get_execution_authorizer(runtime_paths) is None


@pytest.mark.asyncio
async def test_probes_see_a_live_process_that_is_not_ready_while_storage_migrates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup probes pass during both the v2 copy and conversion, without opening readiness."""

    class _NextStartupStepError(Exception):
        pass

    with socket.socket() as finder:
        finder.bind(("127.0.0.1", 0))
        port = finder.getsockname()[1]
    seen: dict[str, httpx.Response] = {}
    created = record_probe_sockets(monkeypatch)

    def relocate(root: Path) -> None:
        retired.assert_called_once()
        assert retired.call_args.args[0].storage_root == runtime_paths.storage_root
        assert file_lock_is_held(root / "tracking/runtime.lock")
        with httpx.Client(trust_env=False) as client:
            seen["health_while_copying"] = client.get(f"http://127.0.0.1:{port}/api/health")
            seen["ready_while_copying"] = client.get(f"http://127.0.0.1:{port}/api/ready")
        migrate_agent_state(root)

    async def convert(_runtime_paths: object, **_kwargs: object) -> None:
        async with httpx.AsyncClient(trust_env=False) as client:
            seen["health"] = await client.get(f"http://127.0.0.1:{port}/api/health")
            seen["ready"] = await client.get(f"http://127.0.0.1:{port}/api/ready")
        raise _NextStartupStepError

    async def load_config(_runtime_paths: object, **_kwargs: object) -> Config:
        async with httpx.AsyncClient(trust_env=False) as client:
            seen["health_while_loading"] = await client.get(f"http://127.0.0.1:{port}/api/health")
        return Config()

    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={},
    )
    with (
        patch("mindroom.orchestrator.setup_logging"),
        patch("mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts") as retired,
        patch("mindroom.orchestration.storage_preparation.migrate_agent_state", side_effect=relocate),
        patch("mindroom.orchestration.storage_preparation.migrate_conversation_storage", side_effect=convert),
        patch("mindroom.orchestrator.load_startup_config", side_effect=load_config),
        pytest.raises(_NextStartupStepError),
    ):
        await main(log_level="INFO", runtime_paths=runtime_paths, api=True, api_host="127.0.0.1", api_port=port)

    for phase in ("health_while_copying", "health_while_loading", "health"):
        assert seen[phase].status_code == 200
    for phase in ("ready_while_copying", "ready"):
        assert (seen[phase].status_code, seen[phase].json()) == (
            503,
            {"status": "starting", "detail": "Preparing runtime storage"},
        )
    [(probe_sock, bound_port)] = created
    assert bound_port == port
    assert probe_sock.fileno() == -1


@pytest.mark.asyncio
async def test_a_taken_api_address_is_a_startup_error_without_a_traceback(tmp_path: Path) -> None:
    """Another process on the API port is a misconfiguration, so the run reports it as a startup error, not a crash."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={},
    )
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        port = occupied.getsockname()[1]
        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts"),
            capture_logs() as logs,
            pytest.raises(PermanentStartupError, match=re.escape(f"Cannot listen on the API address 127.0.0.1:{port}")),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=True, api_host="127.0.0.1", api_port=port)

    assert _logged_errors(logs) == [("MindRoom startup failed", None, False)]


@pytest.mark.asyncio
async def test_startup_ends_the_replies_of_entities_no_longer_configured(tmp_path: Path) -> None:
    """An entity removed while MindRoom was stopped has no bot, so its open replies end at startup."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=Config())
    journal = MagicMock()
    journal.end_entity_replies = AsyncMock(return_value=1)
    config = MagicMock(agents={"general": object()}, teams={"crew": object()})

    with patch.object(orchestrator, "event_journal_store", return_value=journal):
        await orchestrator._end_unconfigured_entity_replies(config)

    ((ends,), _kwargs) = journal.end_entity_replies.call_args
    assert ends("removed")
    assert not any(ends(name) for name in ("general", "crew", ROUTER_AGENT_NAME))


@pytest.mark.asyncio
async def test_entity_removal_keeps_bot_registered_until_cleanup_succeeds(
    tmp_path: Path,
) -> None:
    """Failed cleanup cannot detach a bot whose hook contexts are still live."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "data",
        process_env={},
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=Config())
    bot = MagicMock()
    bot.prepare_for_sync_shutdown = AsyncMock()
    bot.leave_rooms = AsyncMock()
    bot.stop = AsyncMock(side_effect=RuntimeError("cleanup failed"))
    orchestrator.fleet.add("removed", bot)
    orchestrator._approval_recovery.reconcile_removed_entities = AsyncMock(return_value=set())

    with pytest.raises(RuntimeError, match="cleanup failed"):
        await orchestrator.fleet.remove({"removed"})

    assert orchestrator.agent_bots["removed"] is bot


async def _run_start_retry(orchestrator: _MultiAgentOrchestrator, entity_name: str) -> None:
    """Run the fleet's background start retry for one entity to its end, without its backoff."""
    with patch("mindroom.orchestration.entity_fleet.retry_delay_seconds", return_value=0):
        orchestrator.fleet.schedule_retries([entity_name])
        retry = orchestrator.fleet._slots[entity_name].retry_task
        assert retry is not None
        await retry


def _bind_orderly_shutdown(bot: MagicMock) -> None:
    """Give a lightweight bot double the async shutdown protocol."""
    bot.pending_response_owner_count = 0
    bot.pending_response_phase_counts = {}
    bot.deferred_stop_phase = None
    bot.deferred_stop_required = False
    bot.quiesce_matrix_ingestion = AsyncMock()
    bot.stop = AsyncMock()


class TestAgentBot(AgentBotTestBase):
    """Bot behavior tests moved verbatim from tests/test_multi_agent_bot.py."""

    @pytest.mark.asyncio
    async def test_orchestrator_main_fails_after_losing_its_event_journal(self, tmp_path: Path) -> None:
        """A runtime that stopped because it lost its journal exits with a failure, so a supervisor restarts it."""
        reset_runtime_state()

        async def _block_until_cancelled(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        mock_orchestrator = _mock_runtime_orchestrator()
        # The orchestrator keeps running, so only the journal watcher can end the runtime.
        mock_orchestrator.start = AsyncMock(side_effect=_block_until_cancelled)
        mock_orchestrator.stop = AsyncMock()
        mock_orchestrator.running = False
        mock_orchestrator.event_journal_still_usable = AsyncMock(return_value=False)

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.reset_primary_worker_manager"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_block_until_cancelled),
            patch("mindroom.orchestrator._EVENT_JOURNAL_CHECK_SECONDS", 0),
            pytest.raises(EventJournalLostError),
        ):
            await asyncio.wait_for(
                main(log_level="INFO", runtime_paths=self._runtime_paths(tmp_path), api=False),
                timeout=10,
            )

        mock_orchestrator.stop.assert_awaited_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("shutdown_first", [False, True], ids=["poison-first", "shutdown-first"])
    async def test_orchestrator_main_stops_after_a_poisoned_session(self, tmp_path: Path, shutdown_first: bool) -> None:
        """The first poison causes a failure after cleanup, unless shutdown was already requested."""

        def start_auxiliary_tasks(
            _orchestrator: _MultiAgentOrchestrator,
            _runtime_paths: RuntimePaths,
            shutdown_requested: asyncio.Event,
            _journal_lost: asyncio.Event,
        ) -> list[asyncio.Task]:
            if shutdown_first:
                shutdown_requested.set()
            return []

        async def start(orchestrator: _MultiAgentOrchestrator) -> None:
            report_poison = orchestrator.on_session_poisoned
            assert report_poison is not None
            report_poison("code")
            report_poison("other")
            await asyncio.Event().wait()

        expected_exit = (
            nullcontext()
            if shutdown_first
            else pytest.raises(
                MatrixSessionPoisonedError,
                match="MindRoom stopped because code's Matrix durable sync session was poisoned",
            )
        )
        with (
            patch("mindroom.orchestrator.setup_logging"),
            _startup_config_loaded(),
            patch.object(_MultiAgentOrchestrator, "start", new=start),
            patch.object(_MultiAgentOrchestrator, "stop", new_callable=AsyncMock) as stop,
            patch("mindroom.orchestrator._start_auxiliary_tasks", new=start_auxiliary_tasks),
            expected_exit,
        ):
            await asyncio.wait_for(
                main(log_level="INFO", runtime_paths=self._runtime_paths(tmp_path), api=False),
                timeout=10,
            )

        stop.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_orchestrator_main_reraises_permanent_startup_error(self, tmp_path: Path) -> None:
        """Permanent startup errors should stop the process and surface the failure."""
        reset_runtime_state()
        sys.setswitchinterval(0.005)
        blocking_event = asyncio.Event()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=PermanentMatrixStartupError("boom"))
        mock_orchestrator.stop = AsyncMock()
        mock_orchestrator.running = False

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await blocking_event.wait()

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.reset_primary_worker_manager"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            capture_logs() as logs,
            pytest.raises(PermanentMatrixStartupError, match="boom"),
        ):
            await main(log_level="INFO", runtime_paths=self._runtime_paths(tmp_path), api=False)

        # A startup error, such as an account collision, is no crash, so it is logged once without a traceback.
        assert _logged_errors(logs) == [("MindRoom startup failed", None, False)]
        mock_orchestrator.stop.assert_awaited_once()
        # Startup shortens the GIL switch interval before the orchestrator starts.
        assert sys.getswitchinterval() == pytest.approx(0.001)
        state = get_runtime_state()
        assert state.phase == "idle"
        assert state.detail is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "start_error",
        # An orchestrator that returns while no shutdown was requested ends the run as a crash does.
        [RuntimeError("orchestrator crashed"), None],
        ids=["crash", "unexpected return"],
    )
    async def test_the_error_that_ends_the_run_is_logged_once(
        self,
        tmp_path: Path,
        start_error: Exception | None,
    ) -> None:
        """The run logs the error that ends it exactly once, with its traceback."""
        reset_runtime_state()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=start_error)
        mock_orchestrator.stop = AsyncMock()

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            capture_logs() as logs,
            pytest.raises(RuntimeError),
        ):
            await main(log_level="INFO", runtime_paths=self._runtime_paths(tmp_path), api=False)

        assert _logged_errors(logs) == [("Error in MindRoom runtime", None, True)]

    @pytest.mark.asyncio
    async def test_a_failure_the_run_does_not_raise_is_logged_on_its_own(self, tmp_path: Path) -> None:
        """When the orchestrator and the API fail at once, the run ends with the first error and still logs the other."""
        reset_runtime_state()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=RuntimeError("orchestrator crashed"))
        mock_orchestrator.stop = AsyncMock()

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            patch("mindroom.orchestrator._run_api_server", side_effect=RuntimeError("API crashed")),
            capture_logs() as logs,
            pytest.raises(RuntimeError, match="orchestrator crashed"),
        ):
            await main(
                log_level="INFO",
                runtime_paths=self._runtime_paths(tmp_path),
                api=True,
                api_host="127.0.0.1",
                api_port=0,
            )

        assert _logged_errors(logs) == [
            ("runtime_task_failed", "api_server", True),
            ("Error in MindRoom runtime", None, True),
        ]

    @pytest.mark.asyncio
    async def test_a_second_runtime_on_one_storage_root_refuses_to_start(self, tmp_path: Path) -> None:
        """Only one runtime may own a storage root; the second stops before touching it, and the first releases it."""
        runtime_paths = self._runtime_paths(tmp_path)
        lock_path = runtime_paths.storage_root / "tracking" / "runtime.lock"
        running = try_exclusive_file_lock(lock_path)
        assert running is not None
        try:
            with (
                patch("mindroom.orchestration.storage_preparation.migrate_private_storage", new=AsyncMock()) as migrate,
                pytest.raises(PermanentStartupError, match="Another MindRoom is already running"),
            ):
                await main(log_level="INFO", runtime_paths=runtime_paths, api=False)
            migrate.assert_not_awaited()
        finally:
            release_file_lock(running)

        with patch("mindroom.orchestrator._run_runtime", new=AsyncMock()) as run_runtime:
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)
        run_runtime.assert_awaited_once()
        released = try_exclusive_file_lock(lock_path)
        assert released is not None
        release_file_lock(released)

    @pytest.mark.asyncio
    async def test_embedded_uvicorn_signal_handler_requests_application_shutdown(self) -> None:
        """A Uvicorn signal becomes the runtime's shutdown request, which ends the serve loop; a later SIGINT forces exit."""
        shutdown_requested = asyncio.Event()

        async def app(scope: object, receive: object, send: object) -> None:
            del scope
            del receive
            del send

        server = _SignalAwareUvicornServer(
            uvicorn.Config(app, host="127.0.0.1", port=0),
            shutdown_requested,
        )

        with patch("mindroom.orchestrator.logger.info") as mock_info:
            server.handle_exit(signal.SIGTERM, None)

        assert shutdown_requested.is_set()
        assert await server.on_tick(0) is True
        assert server.force_exit is False
        assert server._captured_signals == []
        assert server.received_signal_name == "SIGTERM"
        # A signal can interrupt a log write, so the handler itself must not log.
        mock_info.assert_not_called()

        server.handle_exit(signal.SIGINT, None)
        assert server.force_exit is True

        # As in Uvicorn, SIGINT forces exit once shutdown is underway, also when the runtime itself requested it.
        already_stopping = asyncio.Event()
        already_stopping.set()
        failed_run = _SignalAwareUvicornServer(uvicorn.Config(app, host="127.0.0.1", port=0), already_stopping)
        failed_run.handle_exit(signal.SIGINT, None)
        assert failed_run.force_exit is True

    @pytest.mark.asyncio
    async def test_embedded_uvicorn_stopped_by_a_signal_while_starting_still_runs_the_app_shutdown(self) -> None:
        """A signal that lands while the server starts ends it through Uvicorn's shutdown, so the app's shutdown runs.

        Uvicorn returns without its shutdown when `should_exit` is already set as startup ends.
        """
        lifespan_events: list[str] = []

        @asynccontextmanager
        async def lifespan(_app: object) -> AsyncIterator[None]:
            lifespan_events.append("startup")
            yield
            lifespan_events.append("shutdown")

        async def signal_while_starting(_host: str, _port: int) -> None:
            server.handle_exit(signal.SIGTERM, None)

        server = _SignalAwareUvicornServer(
            uvicorn.Config(Starlette(lifespan=lifespan), host="127.0.0.1", port=0, ws="websockets-sansio"),
            asyncio.Event(),
            on_started=signal_while_starting,
        )
        reset_runtime_state()
        try:
            await asyncio.wait_for(server.serve(), timeout=10)
        finally:
            reset_runtime_state()

        assert lifespan_events == ["startup", "shutdown"]

    @pytest.mark.asyncio
    async def test_embedded_uvicorn_publishes_actual_bound_port_after_startup(self) -> None:
        """Port-zero binds publish the listener's real port only after startup succeeds."""

        async def app(scope: object, receive: object, send: object) -> None:
            del scope
            del receive
            del send

        started: list[tuple[str, int]] = []

        async def record_started(host: str, port: int) -> None:
            started.append((host, port))

        server = _SignalAwareUvicornServer(
            uvicorn.Config(app, host="0.0.0.0", port=0, lifespan="off", ws="websockets-sansio"),  # noqa: S104
            asyncio.Event(),
            on_started=record_started,
        )
        server.config.load()
        server.lifespan = server.config.lifespan_class(server.config)
        reset_runtime_state()
        assert get_api_server_address() is None
        try:
            await server.startup()
            address = get_api_server_address()
            assert address is not None
            listeners = server.servers[0].sockets
            assert listeners is not None
            bound_address = cast(
                "tuple[str, int] | tuple[str, int, int, int]",
                listeners[0].getsockname(),
            )
            bound_port = bound_address[1]
            assert address.base_url == f"http://127.0.0.1:{bound_port}"
            assert started == [(bound_address[0], bound_port)]
        finally:
            await server.shutdown()
            reset_runtime_state()

    @pytest.mark.asyncio
    async def test_matrix_http_drain_leaves_time_for_fastapi_lifespan_shutdown(self, tmp_path: Path) -> None:
        """Fence even an accepted HTTP keep-alive while Matrix drains, then run lifespan with state still bound."""
        runtime = _serving_runtime(self._runtime_paths(tmp_path))
        shutdown = asyncio.Event()
        events: list[str] = []

        async def run_orchestrator() -> None:
            await asyncio.Event().wait()

        async def stuck_matrix_work() -> None:
            try:
                await asyncio.Event().wait()
            finally:
                events.append("matrix_handler_joined")

        @asynccontextmanager
        async def lifespan(_app: object) -> AsyncIterator[None]:
            yield
            assert get_app_state(api_main.app).embedded is not None
            events.append("lifespan_shutdown")

        with patch.object(api_main.app.router, "lifespan_context", lifespan):
            api_task = asyncio.create_task(_run_api_server("127.0.0.1", 0, "ERROR", runtime, shutdown))
            orchestrator_task = asyncio.create_task(run_orchestrator())
            shutdown_wait_task = asyncio.create_task(shutdown.wait())
            monitor = asyncio.create_task(
                _wait_for_runtime_completion(
                    orchestrator_task=orchestrator_task,
                    shutdown_wait_task=shutdown_wait_task,
                    api_task=api_task,
                    shutdown_requested=shutdown,
                    api_server=_EmbeddedApiServerContext(host="127.0.0.1", port=0),
                ),
            )
            tasks = (api_task, orchestrator_task, shutdown_wait_task, monitor)
            try:
                await _await_until(lambda: runtime.matrix_http_target is not None)
                target = runtime.matrix_http_target
                address = get_api_server_address()
                assert target is not None
                assert address is not None
                async with _idle_http_connection(address.host, address.port) as (reader, writer):
                    target.send_notice(
                        ("@alice:example.org", "DEVICE", "pending"),
                        stuck_matrix_work,
                        start_task=asyncio.create_task,
                    )
                    shutdown.set()
                    await _await_until(lambda: runtime.matrix_http_target is None)
                    with pytest.raises(ConnectionRefusedError):
                        await asyncio.open_connection(address.host, address.port)
                    # Send the next request over the already accepted keep-alive.
                    with suppress(ConnectionError):
                        writer.write(_HEALTH_REQUEST)
                        await writer.drain()
                        assert await asyncio.wait_for(reader.read(1), timeout=1) == b""
                    assert events == []
                await monitor
                await api_task
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        assert events == ["matrix_handler_joined", "lifespan_shutdown"]
        assert get_app_state(api_main.app).embedded is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("during_drain", [False, True], ids=["before-grace", "during-grace"])
    async def test_second_sigint_interrupts_matrix_grace(self, tmp_path: Path, during_drain: bool) -> None:
        """Force exit skips the grace wait, but joins cancelled handlers before unbinding shared state."""
        runtime = _serving_runtime(self._runtime_paths(tmp_path))
        app_state = get_app_state(api_main.app)
        started, joined = asyncio.Event(), asyncio.Event()
        servers: list[_SignalAwareUvicornServer] = []

        @contextmanager
        def capture_signals(server: _SignalAwareUvicornServer) -> Iterator[None]:
            # Call the real signal handler without delivering OS signals to the test process.
            servers.append(server)
            yield

        async def stuck_matrix_work() -> None:
            started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)
                assert app_state.embedded is not None
                joined.set()

        with patch.object(_SignalAwareUvicornServer, "capture_signals", capture_signals):
            api_task = asyncio.create_task(_run_api_server("127.0.0.1", 0, "ERROR", runtime, asyncio.Event()))
            try:
                await _await_until(lambda: runtime.matrix_http_target is not None)
                target = runtime.matrix_http_target
                assert target is not None
                target.send_notice(
                    ("@alice:example.org", "DEVICE", "pending"),
                    stuck_matrix_work,
                    start_task=asyncio.create_task,
                )
                await asyncio.wait_for(started.wait(), timeout=2)
                server = servers[0]
                server.handle_exit(signal.SIGINT, None)
                if during_drain:
                    await _await_until(lambda: runtime.matrix_http_target is None)
                    assert not joined.is_set()
                server.handle_exit(signal.SIGINT, None)
                await asyncio.wait_for(api_task, timeout=2)
            finally:
                api_task.cancel()
                await asyncio.gather(api_task, return_exceptions=True)

        assert joined.is_set()
        assert runtime.matrix_http_target is None
        assert app_state.embedded is None

    @pytest.mark.asyncio
    async def test_run_api_server_fails_fast_when_serve_returns_unexpectedly(self, tmp_path: Path) -> None:
        """server.serve() returning outside shutdown should be a fatal API lifecycle failure."""

        class ReturningServer:
            should_exit = False
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_started, on_stopping

            async def serve(self) -> None:
                set_api_server_address("127.0.0.1", 8765)

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()) as mock_uvicorn_config,
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.api.main.initialize_api_app"),
            capture_logs() as logs,
            pytest.raises(
                RuntimeError,
                match=r"^Embedded API server on 127\.0\.0\.1:0 exited unexpectedly: server\.serve\(\) returned while",
            ),
        ):
            await _run_api_server(
                "127.0.0.1",
                0,
                "INFO",
                _serving_runtime(self._runtime_paths(tmp_path)),
                asyncio.Event(),
            )

        mock_uvicorn_config.assert_called_once_with(
            ANY,
            host="127.0.0.1",
            port=0,
            log_level="info",
            ws="websockets-sansio",
            timeout_graceful_shutdown=5,
        )
        # The run that awaits the server logs the error once it ends.
        assert _logged_errors(logs) == []
        assert get_api_server_address() is None

    @pytest.mark.asyncio
    async def test_run_api_server_lends_the_runtime_and_withdraws_it_on_shutdown(self, tmp_path: Path) -> None:
        """The served API reads the runtime's own live state, and none of it once the server stops."""
        runtime = _serving_runtime(self._runtime_paths(tmp_path))
        app_state = get_app_state(api_main.app)

        targets: list[MatrixHttpTarget] = []

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_stopping
                self.on_started = on_started

            async def serve(self) -> None:
                assert runtime.matrix_http_target is None
                assert self.on_started is not None
                await self.on_started("127.0.0.1", 8765)
                target = runtime.matrix_http_target
                assert target is not None
                assert target.asgi_app is api_main.client_api_app
                assert target.boot_epoch == app_state.boot_epoch
                targets.append(target)
                lent = app_state.runtime
                assert lent.knowledge_refresh_scheduler is runtime.knowledge_refresh_scheduler
                assert lent.agent_reply_memberships is runtime.agent_reply_memberships
                assert lent.response_admission_gate is runtime.response_admission_gate
                assert lent.budget_monitor is runtime.budgets
                assert lent.scheduled_tasks is runtime.scheduled_tasks
                assert lent.thread_export_runner is runtime._thread_export_runner
                assert lent.leave_matrix_room == runtime.leave_matrix_room
                assert lent.active_calls == runtime.active_call_identities
                assert lent.active_script_runs == runtime.script_runtime.active_runs
                assert lent.config_reload_status() is runtime.config_reload.status
                assert app_state.agent_cli_registry is runtime.agent_cli_registry
                assert api_main.app.state.script_tool_broker is runtime.script_runtime.broker
                assert lent.script_worker_keepalive == runtime.script_runtime.touch_live_workers
                assert lent.call_transcripts == runtime._call_transcripts_runtime.service

        shutdown_requested = asyncio.Event()
        shutdown_requested.set()
        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
        ):
            await _run_api_server("127.0.0.1", 8765, "INFO", runtime, shutdown_requested)

        assert runtime.matrix_http_target is None
        assert len(targets) == 1
        assert targets[0].closing
        assert app_state.embedded is None
        assert app_state.agent_cli_registry is None
        assert api_main.app.state.script_tool_broker is None

    @pytest.mark.asyncio
    async def test_run_api_server_runs_the_egress_broker_on_the_committed_config(self, tmp_path: Path) -> None:
        """The egress broker runs while the API server serves, and reads the API's committed config."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("router:\n  model: default\n", encoding="utf-8")
        runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
        providers: list[Callable[[], Config | None]] = []
        read_while_serving: list[tuple[Config | None, Config]] = []

        @asynccontextmanager
        async def recording_broker(
            paths: object,
            *,
            config_provider: Callable[[], Config | None],
        ) -> AsyncIterator[None]:
            assert paths is runtime_paths
            providers.append(config_provider)
            yield

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_started, on_stopping

            async def serve(self) -> None:
                [provider] = providers
                committed = api_config_lifecycle.read_app_committed_runtime_config(api_main.app)[0]
                read_while_serving.append((provider(), committed))

        shutdown_requested = asyncio.Event()
        shutdown_requested.set()
        # `mindroom run` publishes its first config load before the API serves.
        await config_lifecycle_module.load_startup_config(runtime_paths, api_enabled=True)
        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.egress_broker.service.serve_egress_broker", recording_broker),
        ):
            await _run_api_server("127.0.0.1", 8765, "INFO", _serving_runtime(runtime_paths), shutdown_requested)

        [(provided, committed)] = read_while_serving
        assert provided is committed

    @pytest.mark.asyncio
    async def test_run_api_server_serves_plugin_origins_beside_the_api(
        self,
        tmp_path: Path,
        unused_tcp_port: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With its port set, the plugin origins listener answers while the API serves, and stops with it."""
        created = record_listener_sockets(monkeypatch)
        port = unused_tcp_port
        config_path = tmp_path / "config.yaml"
        config_path.write_text("router:\n  model: default\n", encoding="utf-8")
        runtime_paths = resolve_runtime_paths(
            config_path=config_path,
            storage_path=tmp_path / "data",
            process_env={"MINDROOM_PLUGIN_ORIGIN_PORT": str(port)},
        )
        answers: list[httpx.Response] = []

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_started, on_stopping

            async def serve(self) -> None:
                # The listener's socket listens before the API serves, so the request waits for it rather than fail.
                async with httpx.AsyncClient() as client:
                    answers.append(await client.get(f"http://127.0.0.1:{port}/", headers={"host": "x.demo.localhost"}))
                shutdown_requested.set()
                await _await_until(lambda: created[0][0].fileno() == -1)

        shutdown_requested = asyncio.Event()
        await config_lifecycle_module.load_startup_config(runtime_paths, api_enabled=True)
        with patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer):
            await _run_api_server("127.0.0.1", 8765, "INFO", _serving_runtime(runtime_paths), shutdown_requested)

        [answer] = answers
        assert (answer.status_code, answer.headers["content-security-policy"]) == (404, "frame-ancestors 'self'")
        [(sock, bound_port)] = created
        assert bound_port == port
        assert sock.fileno() == -1
        assert not any(task.get_name() == "plugin_origins_listener" for task in asyncio.all_tasks())

    @pytest.mark.asyncio
    async def test_run_api_server_refuses_a_plugin_origin_port_that_is_the_apis(self, tmp_path: Path) -> None:
        """An origin port equal to the API's fails the start, naming the setting, before the API serves."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text("router:\n  model: default\n", encoding="utf-8")
        runtime_paths = resolve_runtime_paths(
            config_path=config_path,
            storage_path=tmp_path / "data",
            process_env={"MINDROOM_PLUGIN_ORIGIN_PORT": "8765"},
        )

        with (
            patch("mindroom.orchestrator._SignalAwareUvicornServer") as server,
            pytest.raises(ValueError, match="MINDROOM_PLUGIN_ORIGIN_PORT must differ from the API's port"),
        ):
            await _run_api_server("127.0.0.1", 8765, "INFO", _serving_runtime(runtime_paths), asyncio.Event())

        server.return_value.serve.assert_not_called()

    @pytest.mark.asyncio
    async def test_run_api_server_serves_the_tailnet_ssh_gateway_beside_the_api(
        self,
        tmp_path: Path,
        unused_tcp_port: int,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With the gateway's token set, its listener answers from the runtime's config while the API serves."""
        created = record_listener_sockets(monkeypatch)
        port = unused_tcp_port
        config_path = tmp_path / "config.yaml"
        config_path.write_text("router:\n  model: default\n", encoding="utf-8")
        runtime_paths = resolve_runtime_paths(
            config_path=config_path,
            storage_path=tmp_path / "data",
            process_env={"MINDROOM_TAILNET_SSH_GATEWAY_TOKEN": "tok", "MINDROOM_TAILNET_SSH_PORT": str(port)},
        )
        answers: list[tuple[int, object]] = []

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_started, on_stopping

            async def serve(self) -> None:
                assert get_app_state(api_main.app).tailnet_ssh_status == GatewayStatus()
                async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                    for headers in ({}, {"Authorization": "Bearer tok"}):
                        answer = await client.get("/links", headers=headers)
                        answers.append((answer.status_code, answer.json()))
                shutdown_requested.set()
                await _await_until(lambda: created[0][0].fileno() == -1)

        shutdown_requested = asyncio.Event()
        await config_lifecycle_module.load_startup_config(runtime_paths, api_enabled=True)
        with patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer):
            await _run_api_server("127.0.0.1", 8765, "INFO", _serving_runtime(runtime_paths), shutdown_requested)

        assert answers == [(401, {"detail": "Unauthorized"}), (200, [])]
        assert get_app_state(api_main.app).tailnet_ssh_status is None
        [(sock, bound_port)] = created
        assert bound_port == port
        assert sock.fileno() == -1
        assert not any(task.get_name() == "tailnet_ssh_gateway_listener" for task in asyncio.all_tasks())

    @pytest.mark.asyncio
    async def test_run_api_server_binds_process_local_script_runtime(self, tmp_path: Path) -> None:
        """The API gateway and its dedicated listener must receive the lifecycle-owned broker without replacing it."""

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_stopping
                self.on_started = on_started

            async def serve(self) -> None:
                set_api_server_address("127.0.0.1", 8765)
                app_state = get_app_state(api_main.app)
                assert api_main.app.state.script_tool_broker is script_runtime.broker
                assert api_main.app.state.workflow_engine is runtime._workflow_runtime.engine
                assert app_state.runtime.script_worker_keepalive is script_runtime.touch_live_workers
                assert callable(self.on_started)
                await self.on_started("127.0.0.1", 43210)

        shutdown_requested = asyncio.Event()
        shutdown_requested.set()
        script_runtime = SimpleNamespace(
            broker=MagicMock(),
            bind_api=MagicMock(),
            unbind_api=AsyncMock(),
            touch_live_workers=MagicMock(),
            active_runs=AsyncMock(return_value=[]),
        )
        runtime_paths = self._runtime_paths(tmp_path)
        runtime = _serving_runtime(runtime_paths, script_runtime)

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.api.main.initialize_api_app"),
            patch("mindroom.api.script_gateway.serve_script_gateway_listener", return_value=nullcontext()) as listener,
        ):
            await _run_api_server("127.0.0.1", 8765, "INFO", runtime, shutdown_requested)

        script_runtime.bind_api.assert_called_once_with("http://127.0.0.1:43210/api/script-gateway")
        script_runtime.unbind_api.assert_awaited_once_with()
        assert api_main.app.state.script_tool_broker is None
        assert api_main.app.state.workflow_engine is None
        assert get_app_state(api_main.app).embedded is None
        listener.assert_called_once_with(
            runtime_paths,
            host="127.0.0.1",
            broker=script_runtime.broker,
            log_level="INFO",
            agent_cli_registry=runtime.agent_cli_registry,
            workflow_engine=runtime._workflow_runtime.engine,
            stop_event=shutdown_requested,
        )

    @pytest.mark.asyncio
    async def test_run_api_server_starts_without_optional_worker_script_gateway(self, tmp_path: Path) -> None:
        """An unused worker-script callback must not make the whole API unavailable."""

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_stopping
                self.on_started = on_started

            async def serve(self) -> None:
                assert callable(self.on_started)
                await self.on_started("127.0.0.1", 43210)

        runtime_paths = RuntimePaths(
            config_path=tmp_path / "config.yaml",
            config_dir=tmp_path,
            env_path=tmp_path / ".env",
            storage_root=tmp_path / "storage",
            control_state_root=tmp_path / "control",
            process_env={
                "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
                "MINDROOM_WORKER_BACKEND": "static_runner",
                "MINDROOM_SANDBOX_PROXY_URL": "http://sandbox-runner.test",
            },
        )
        shutdown_requested = asyncio.Event()
        shutdown_requested.set()
        script_runtime = SimpleNamespace(
            broker=MagicMock(),
            bind_api=MagicMock(),
            unbind_api=AsyncMock(),
            touch_live_workers=MagicMock(),
            active_runs=AsyncMock(return_value=[]),
        )

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.api.main.initialize_api_app"),
        ):
            await _run_api_server(
                "127.0.0.1",
                8765,
                "INFO",
                _serving_runtime(runtime_paths, script_runtime),
                shutdown_requested,
            )

        script_runtime.bind_api.assert_called_once_with("")
        script_runtime.unbind_api.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_run_api_server_disables_scripts_for_invalid_implicit_public_gateway(self, tmp_path: Path) -> None:
        """An unrelated public origin must not make the whole API unavailable."""

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_stopping
                self.on_started = on_started

            async def serve(self) -> None:
                assert callable(self.on_started)
                await self.on_started("127.0.0.1", 43210)

        runtime_paths = RuntimePaths(
            config_path=tmp_path / "config.yaml",
            config_dir=tmp_path,
            env_path=tmp_path / ".env",
            storage_root=tmp_path / "storage",
            control_state_root=tmp_path / "control",
            process_env={
                "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
                "MINDROOM_WORKER_BACKEND": "static_runner",
                "MINDROOM_SANDBOX_PROXY_URL": "http://sandbox-runner.test",
                "MINDROOM_PUBLIC_URL": "not-a-url",
            },
        )
        shutdown_requested = asyncio.Event()
        shutdown_requested.set()
        script_runtime = SimpleNamespace(
            broker=MagicMock(),
            bind_api=MagicMock(),
            unbind_api=AsyncMock(),
            touch_live_workers=MagicMock(),
            active_runs=AsyncMock(return_value=[]),
        )

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.api.main.initialize_api_app"),
        ):
            await _run_api_server(
                "127.0.0.1",
                8765,
                "INFO",
                _serving_runtime(runtime_paths, script_runtime),
                shutdown_requested,
            )

        script_runtime.bind_api.assert_called_once_with("")
        script_runtime.unbind_api.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_run_api_server_rejects_invalid_explicit_script_gateway(self, tmp_path: Path) -> None:
        """An invalid explicit script gateway remains a startup configuration error."""

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: Callable[[str, int], Awaitable[None]] | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_stopping
                self.on_started = on_started

            async def serve(self) -> None:
                assert callable(self.on_started)
                await self.on_started("127.0.0.1", 43210)

        runtime_paths = RuntimePaths(
            config_path=tmp_path / "config.yaml",
            config_dir=tmp_path,
            env_path=tmp_path / ".env",
            storage_root=tmp_path / "storage",
            control_state_root=tmp_path / "control",
            process_env={
                "MINDROOM_SANDBOX_EXECUTION_MODE": "selective",
                "MINDROOM_WORKER_BACKEND": "static_runner",
                "MINDROOM_SANDBOX_PROXY_URL": "http://sandbox-runner.test",
                "MINDROOM_SCRIPT_GATEWAY_URL": "not-a-url",
            },
        )

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.api.main.initialize_api_app"),
            pytest.raises(ValueError, match=r"valid HTTP\(S\) URL"),
        ):
            await _run_api_server(
                "127.0.0.1",
                8765,
                "INFO",
                _serving_runtime(
                    runtime_paths,
                    SimpleNamespace(
                        broker=MagicMock(),
                        bind_api=MagicMock(),
                        unbind_api=AsyncMock(),
                        touch_live_workers=MagicMock(),
                        active_runs=AsyncMock(return_value=[]),
                    ),
                ),
                asyncio.Event(),
            )

    @pytest.mark.asyncio
    async def test_run_api_server_allows_expected_shutdown_after_serve_returns(self, tmp_path: Path) -> None:
        """server.serve() returning after an intentional shutdown should not be fatal."""

        class ReturningServer:
            should_exit = True
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: object | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_started, on_stopping

            async def serve(self) -> None:
                set_api_server_address("127.0.0.1", 8765)

        shutdown_requested = asyncio.Event()
        shutdown_requested.set()

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ReturningServer),
            patch("mindroom.api.main.initialize_api_app"),
        ):
            await _run_api_server(
                "127.0.0.1",
                0,
                "INFO",
                _serving_runtime(self._runtime_paths(tmp_path)),
                shutdown_requested,
            )

        assert get_api_server_address() is None

    @pytest.mark.asyncio
    async def test_run_api_server_converts_uvicorn_system_exit_to_runtime_error(self, tmp_path: Path) -> None:
        """Uvicorn bind failures call sys.exit; the embedded task should report a normal runtime failure."""

        class ExitingServer:
            should_exit = False
            force_exit = False
            received_signal_name = None

            def __init__(
                self,
                _config: object,
                _shutdown_requested: asyncio.Event | None,
                *,
                on_started: object | None = None,
                on_stopping: object | None = None,
            ) -> None:
                del on_started, on_stopping

            async def serve(self) -> None:
                raise SystemExit(1)

        with (
            patch("mindroom.orchestrator.uvicorn.Config", return_value=object()),
            patch("mindroom.orchestrator._SignalAwareUvicornServer", ExitingServer),
            patch("mindroom.api.main.initialize_api_app"),
            capture_logs() as logs,
            pytest.raises(
                RuntimeError,
                match=r"^Embedded API server on 127\.0\.0\.1:0 exited unexpectedly: server\.serve\(\) raised SystemExit$",
            ) as exc_info,
        ):
            await _run_api_server(
                "127.0.0.1",
                0,
                "INFO",
                _serving_runtime(self._runtime_paths(tmp_path)),
                asyncio.Event(),
            )

        cause = exc_info.value.__cause__
        assert isinstance(cause, SystemExit)
        assert cause.code == 1
        assert _logged_errors(logs) == []

    @pytest.mark.asyncio
    async def test_runtime_completion_raises_done_orchestrator_failure_before_clean_shutdown_return(self) -> None:
        """Simultaneous shutdown/API completion must not hide orchestrator failures."""
        shutdown_requested = asyncio.Event()
        shutdown_requested.set()

        async def _failed_orchestrator() -> None:
            msg = "orchestrator failed during shutdown"
            raise RuntimeError(msg)

        async def _api_done() -> None:
            return None

        orchestrator_task = asyncio.create_task(_failed_orchestrator(), name="orchestrator")
        shutdown_wait_task = asyncio.create_task(shutdown_requested.wait(), name="application_shutdown_wait")
        api_task = asyncio.create_task(_api_done(), name="api_server")
        await asyncio.sleep(0)

        try:
            with pytest.raises(RuntimeError, match="orchestrator failed during shutdown"):
                await _wait_for_runtime_completion(
                    orchestrator_task=orchestrator_task,
                    shutdown_wait_task=shutdown_wait_task,
                    api_task=api_task,
                    shutdown_requested=shutdown_requested,
                    api_server=_EmbeddedApiServerContext(host="127.0.0.1", port=0),
                )
        finally:
            await asyncio.gather(orchestrator_task, shutdown_wait_task, api_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_runtime_completion_raises_orchestrator_failure_during_api_shutdown_grace(self) -> None:
        """API shutdown grace keeps observing orchestrator failures, and a failure ends the API's window at once.

        Runtime cleanup waits only for a server still running, so a server left running would get a second window.
        """
        shutdown_requested = asyncio.Event()
        shutdown_requested.set()

        async def _failed_orchestrator() -> None:
            await asyncio.sleep(0.01)
            msg = "orchestrator failed during API shutdown grace"
            raise RuntimeError(msg)

        async def _blocked_api() -> None:
            await asyncio.Event().wait()

        orchestrator_task = asyncio.create_task(_failed_orchestrator(), name="orchestrator")
        shutdown_wait_task = asyncio.create_task(shutdown_requested.wait(), name="application_shutdown_wait")
        api_task = asyncio.create_task(_blocked_api(), name="api_server")

        try:
            with (
                patch("mindroom.orchestrator._EMBEDDED_API_SHUTDOWN_GRACE_SECONDS", 0.05),
                pytest.raises(RuntimeError, match="orchestrator failed during API shutdown grace"),
            ):
                await _wait_for_runtime_completion(
                    orchestrator_task=orchestrator_task,
                    shutdown_wait_task=shutdown_wait_task,
                    api_task=api_task,
                    shutdown_requested=shutdown_requested,
                    api_server=_EmbeddedApiServerContext(host="127.0.0.1", port=0),
                )
            assert api_task.cancelled()
        finally:
            api_task.cancel()
            await asyncio.gather(orchestrator_task, shutdown_wait_task, api_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_runtime_completion_raises_when_orchestrator_returns_without_shutdown_request(self) -> None:
        """A clean orchestrator return without a shutdown signal should restart the service."""
        shutdown_requested = asyncio.Event()

        async def _orchestrator_done() -> None:
            return None

        orchestrator_task = asyncio.create_task(_orchestrator_done(), name="orchestrator")
        shutdown_wait_task = asyncio.create_task(shutdown_requested.wait(), name="application_shutdown_wait")
        await asyncio.sleep(0)

        try:
            with pytest.raises(RuntimeError, match="MindRoom orchestrator exited unexpectedly"):
                await _wait_for_runtime_completion(
                    orchestrator_task=orchestrator_task,
                    shutdown_wait_task=shutdown_wait_task,
                    api_task=None,
                    shutdown_requested=shutdown_requested,
                    api_server=_EmbeddedApiServerContext(host="127.0.0.1", port=0),
                )
        finally:
            shutdown_wait_task.cancel()
            await asyncio.gather(orchestrator_task, shutdown_wait_task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_runtime_completion_cancels_an_api_task_that_outlives_its_shutdown_grace(self) -> None:
        """A stuck API task gets one grace window: the timeout is logged, then the task is cancelled before cleanup."""
        shutdown_requested = asyncio.Event()
        shutdown_requested.set()
        events: list[str] = []

        async def _stuck_api() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                events.append("api_cancelled")
                raise

        def _record_warning(*_args: object, **_kwargs: object) -> None:
            events.append("timeout_logged")

        orchestrator_task = asyncio.create_task(asyncio.Event().wait(), name="orchestrator")
        shutdown_wait_task = asyncio.create_task(shutdown_requested.wait(), name="application_shutdown_wait")
        api_task = asyncio.create_task(_stuck_api(), name="api_server")
        try:
            with (
                patch("mindroom.orchestrator.logger.warning", side_effect=_record_warning) as mock_warning,
                patch("mindroom.orchestrator._EMBEDDED_API_SHUTDOWN_GRACE_SECONDS", 0.01),
            ):
                await _wait_for_runtime_completion(
                    orchestrator_task=orchestrator_task,
                    shutdown_wait_task=shutdown_wait_task,
                    api_task=api_task,
                    shutdown_requested=shutdown_requested,
                    api_server=_EmbeddedApiServerContext(host="127.0.0.1", port=0),
                )
            # Runtime cleanup waits only for a server still running, so it gives this one no second window.
            assert api_task.cancelled()
        finally:
            orchestrator_task.cancel()
            await asyncio.gather(orchestrator_task, shutdown_wait_task, api_task, return_exceptions=True)

        assert events == ["timeout_logged", "api_cancelled"]
        mock_warning.assert_called_once_with(
            "embedded_api_server_shutdown_timeout",
            host="127.0.0.1",
            port=0,
            timeout_seconds=0.01,
        )

    @pytest.mark.asyncio
    async def test_orchestrator_main_waits_for_api_server_graceful_shutdown_after_request(
        self,
        tmp_path: Path,
    ) -> None:
        """Fence script checks before the embedded API drains, then tear down the orchestrator."""
        reset_runtime_state()
        api_shutdown_started = asyncio.Event()
        api_allow_finish = asyncio.Event()
        api_completed = asyncio.Event()
        api_cancelled = asyncio.Event()
        start_blocker = asyncio.Event()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.stop = AsyncMock()

        async def _start() -> None:
            await start_blocker.wait()

        async def _api_requests_shutdown_then_finishes(
            _host: str,
            _port: int,
            _log_level: str,
            orchestrator: object,
            shutdown_requested: asyncio.Event,
            *,
            api_socket_holder: Path | None,
        ) -> None:
            assert orchestrator is mock_orchestrator
            assert api_socket_holder == tmp_path / "holder.sock"
            shutdown_requested.set()
            api_shutdown_started.set()
            try:
                await api_allow_finish.wait()
            except asyncio.CancelledError:
                api_cancelled.set()
                raise
            api_completed.set()

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        mock_orchestrator.start = AsyncMock(side_effect=_start)

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            patch("mindroom.orchestrator.serve_startup_probes", return_value=nullcontext()) as probes,
            patch("mindroom.orchestrator._run_api_server", side_effect=_api_requests_shutdown_then_finishes),
        ):
            main_task = asyncio.create_task(
                main(
                    log_level="INFO",
                    runtime_paths=self._runtime_paths(tmp_path),
                    api=True,
                    api_host="127.0.0.1",
                    api_port=0,
                    api_socket_holder=tmp_path / "holder.sock",
                ),
            )
            try:
                await asyncio.wait_for(api_shutdown_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
                await _await_until(lambda: mock_orchestrator.begin_shutdown.called)
                mock_orchestrator.reactive_triggers.begin_shutdown.assert_called_once()
                mock_orchestrator.config_reload.begin_shutdown.assert_called_once()
                mock_orchestrator.workflow_engine.begin_shutdown.assert_called_once()
                mock_orchestrator.agent_cli_registry.begin_shutdown.assert_called_once()
                mock_orchestrator.stop.assert_not_awaited()
                assert not main_task.done()
                assert not api_cancelled.is_set()
                api_allow_finish.set()
                await asyncio.wait_for(main_task, timeout=SETTLE_TIMEOUT_SECONDS)
            finally:
                api_allow_finish.set()
                if not main_task.done():
                    main_task.cancel()
                await asyncio.gather(main_task, return_exceptions=True)

        assert api_completed.is_set()
        assert not api_cancelled.is_set()
        mock_orchestrator.stop.assert_awaited_once()
        probes.assert_called_once_with(
            "127.0.0.1",
            0,
            detail="Preparing runtime storage",
            socket_holder=tmp_path / "holder.sock",
        )

    @pytest.mark.asyncio
    async def test_orchestrator_main_stops_when_api_server_requests_shutdown(self, tmp_path: Path) -> None:
        """Regression coverage for API server signal shutdown not leaving the process half alive."""
        reset_runtime_state()
        start_released = asyncio.Event()
        mock_orchestrator = _mock_runtime_orchestrator()

        async def _start() -> None:
            await start_released.wait()

        async def _stop() -> None:
            start_released.set()

        async def _api_requests_shutdown(
            _host: str,
            _port: int,
            _log_level: str,
            orchestrator: object,
            shutdown_requested: asyncio.Event,
            *,
            api_socket_holder: Path | None,
        ) -> None:
            assert orchestrator is mock_orchestrator
            assert api_socket_holder is None
            shutdown_requested.set()

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        mock_orchestrator.start = AsyncMock(side_effect=_start)
        mock_orchestrator.stop = AsyncMock(side_effect=_stop)

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            patch("mindroom.orchestrator._run_api_server", side_effect=_api_requests_shutdown),
        ):
            await main(
                log_level="INFO",
                runtime_paths=self._runtime_paths(tmp_path),
                api=True,
                api_host="127.0.0.1",
                api_port=0,
            )

        mock_orchestrator.stop.assert_awaited_once()
        mock_orchestrator.start.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_runtime_cleanup_finishes_requested_shutdown_after_repeated_signal_cancels(
        self,
    ) -> None:
        """Repeated SIGINT cancellation must not abort cleanup started by the first signal."""
        cleanup_started = asyncio.Event()
        cleanup_released = asyncio.Event()

        async def _cleanup() -> None:
            cleanup_started.set()
            await cleanup_released.wait()

        cleanup_task = asyncio.create_task(_cleanup())
        wait_task = asyncio.create_task(
            _wait_for_runtime_shutdown_cleanup(
                cleanup_task,
                shutdown_was_requested=True,
            ),
        )
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)
        await asyncio.sleep(0)
        wait_task.cancel()
        await asyncio.sleep(0)
        wait_task.cancel()
        cleanup_released.set()
        await asyncio.wait_for(wait_task, timeout=1)

        assert cleanup_task.done()

    @pytest.mark.asyncio
    async def test_runtime_shutdown_stops_core_before_waiting_for_auxiliary_tasks(
        self,
    ) -> None:
        """A stuck watcher cannot delay Matrix quiesce and owned cleanup."""
        auxiliary_started = asyncio.Event()
        auxiliary_cancelled = asyncio.Event()
        core_stop_started = asyncio.Event()

        async def stubborn_auxiliary() -> None:
            auxiliary_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                auxiliary_cancelled.set()
                await core_stop_started.wait()
                raise

        auxiliary_task = asyncio.create_task(stubborn_auxiliary())
        await asyncio.wait_for(auxiliary_started.wait(), timeout=1)
        orchestrator = MagicMock()

        async def stop_core() -> None:
            core_stop_started.set()

        orchestrator.stop = AsyncMock(side_effect=stop_core)

        finishing = asyncio.create_task(
            _finish_runtime_shutdown(
                shutdown_wait_task=None,
                api_task=None,
                orchestrator_task=None,
                auxiliary_tasks=[auxiliary_task],
                orchestrator=orchestrator,
                stall_detector=None,
            ),
        )
        try:
            await asyncio.wait_for(core_stop_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        finally:
            core_stop_started.set()
            await finishing

        assert auxiliary_cancelled.is_set()
        orchestrator.stop.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_runtime_shutdown_cancels_an_api_task_that_outlives_its_grace(self) -> None:
        """A failed run's API that cannot finish stopping is cancelled after one grace window, so cleanup never hangs."""
        api_task = asyncio.create_task(asyncio.Event().wait(), name="api_server")

        with patch("mindroom.orchestrator._EMBEDDED_API_SHUTDOWN_GRACE_SECONDS", 0.01):
            await asyncio.wait_for(
                _finish_runtime_shutdown(
                    shutdown_wait_task=None,
                    api_task=api_task,
                    orchestrator_task=None,
                    auxiliary_tasks=[],
                    orchestrator=None,
                    stall_detector=None,
                ),
                timeout=5,
            )

        assert api_task.cancelled()

    @pytest.mark.asyncio
    async def test_worker_teardown_does_not_block_the_event_loop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The loop can process callbacks while the worker manager is still shutting down."""
        loop = asyncio.get_running_loop()
        loop_ran = threading.Event()

        def shutdown_workers() -> None:
            loop.call_soon_threadsafe(loop_ran.set)
            assert loop_ran.wait(timeout=3), "worker shutdown blocked the event loop"

        monkeypatch.setattr(orchestrator_module, "shutdown_primary_worker_manager", shutdown_workers)
        await _finish_runtime_shutdown(
            shutdown_wait_task=None,
            api_task=None,
            orchestrator_task=None,
            auxiliary_tasks=[],
            orchestrator=None,
            stall_detector=None,
        )

    @pytest.mark.asyncio
    async def test_runtime_shutdown_runs_every_process_closer_when_one_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failing process-wide closer neither skips the closers after it nor ends the rest of the cleanup."""
        closed: list[str] = []

        async def failing() -> None:
            closed.append("failing")
            msg = "closer failed"
            raise RuntimeError(msg)

        async def succeeding() -> None:
            closed.append("succeeding")

        monkeypatch.setattr(runtime_shutdown_module, "_PROCESS_SHUTDOWN_CLOSERS", [failing, succeeding])

        await _finish_runtime_shutdown(
            shutdown_wait_task=None,
            api_task=None,
            orchestrator_task=None,
            auxiliary_tasks=[],
            orchestrator=None,
            stall_detector=None,
        )

        assert closed == ["failing", "succeeding"]

    @pytest.mark.asyncio
    async def test_runtime_cleanup_preserves_unrequested_cancellation_after_cleanup_failure(
        self,
    ) -> None:
        """Cleanup failure must not replace cancellation from an embedding caller."""
        cleanup_started = asyncio.Event()

        async def _failing_cleanup() -> None:
            cleanup_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                msg = "cleanup failed"
                raise RuntimeError(msg) from exc

        cleanup_task = asyncio.create_task(_failing_cleanup())
        wait_task = asyncio.create_task(
            _wait_for_runtime_shutdown_cleanup(
                cleanup_task,
                shutdown_was_requested=False,
            ),
        )
        await asyncio.wait_for(cleanup_started.wait(), timeout=1)
        await asyncio.sleep(0)
        wait_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await wait_task
        with pytest.raises(RuntimeError, match="cleanup failed"):
            cleanup_task.result()

    @pytest.mark.asyncio
    async def test_orchestrator_main_fails_when_api_server_exits_unexpectedly(self, tmp_path: Path) -> None:
        """An unexpected API-server task failure should stop the top-level run non-silently."""
        reset_runtime_state()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.stop = AsyncMock()
        start_blocker = asyncio.Event()

        async def _start() -> None:
            await start_blocker.wait()

        mock_orchestrator.start = AsyncMock(side_effect=_start)

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            patch("mindroom.orchestrator._run_api_server", side_effect=RuntimeError("API crashed")),
            pytest.raises(RuntimeError, match="API crashed"),
        ):
            await main(
                log_level="INFO",
                runtime_paths=self._runtime_paths(tmp_path),
                api=True,
                api_host="127.0.0.1",
                api_port=0,
            )

        mock_orchestrator.stop.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_orchestrator_main_watches_resolved_config_path(self, tmp_path: Path) -> None:
        """The top-level config watcher should follow the orchestrator's canonical config path."""
        reset_runtime_state()
        watched_paths: list[Path] = []
        config_watcher_ran = asyncio.Event()
        resolved_config_path = (tmp_path / "nested" / "config.yaml").resolve()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.runtime_paths.config_path = resolved_config_path
        mock_orchestrator.stop = AsyncMock()

        async def _watch_config_task(path: Path, _orchestrator: object) -> None:
            watched_paths.append(path)
            config_watcher_ran.set()

        async def _run_auxiliary(task_name: str, operation: Callable[[], Awaitable[None]]) -> None:
            del task_name
            await operation()

        async def _start() -> None:
            await asyncio.wait_for(config_watcher_ran.wait(), timeout=1)
            msg = "boom"
            raise PermanentMatrixStartupError(msg)

        mock_orchestrator.start = AsyncMock(side_effect=_start)

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._watch_config_task", side_effect=_watch_config_task),
            patch("mindroom.orchestrator._watch_skills_task", new=AsyncMock()),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", side_effect=_run_auxiliary),
            pytest.raises(PermanentMatrixStartupError, match="boom"),
        ):
            await main(log_level="INFO", runtime_paths=self._runtime_paths(tmp_path), api=False)

        assert watched_paths == [resolved_config_path]

    @pytest.mark.asyncio
    async def test_orchestrator_main_launches_workers_from_the_fully_applied_config_until_they_shut_down(
        self,
        tmp_path: Path,
    ) -> None:
        """Dedicated workers launch from the fully applied config, or startup's loaded one before it, through shutdown."""
        reset_runtime_state()
        runtime_paths = self._runtime_paths(tmp_path)
        loaded = Config()
        applied = Config()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.stop = AsyncMock()
        mock_orchestrator.config_reload.fully_applied_config = None
        seen: dict[str, object] = {}

        async def _start() -> None:
            seen["loaded"] = workers_runtime_module.current_worker_launch_config(runtime_paths).config
            # Once a config is fully applied, a later published config that has not finished applying is not used.
            mock_orchestrator.config_reload.fully_applied_config = applied
            mock_orchestrator.config = Config()
            seen["start"] = workers_runtime_module.current_worker_launch_config(runtime_paths).config
            msg = "stop after the launch check"
            raise RuntimeError(msg)

        def _shutdown_workers() -> None:
            seen["shutdown"] = workers_runtime_module.current_worker_launch_config(runtime_paths).config

        mock_orchestrator.start = AsyncMock(side_effect=_start)
        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.load_startup_config", new=AsyncMock(return_value=loaded)),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=AsyncMock()),
            patch("mindroom.orchestrator.shutdown_primary_worker_manager", side_effect=_shutdown_workers),
            pytest.raises(RuntimeError, match="stop after the launch check"),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        assert seen["loaded"] is loaded
        assert seen["start"] is applied
        assert seen["shutdown"] is applied
        with pytest.raises(WorkerBackendError, match="applied config"):
            workers_runtime_module.current_worker_launch_config(runtime_paths)

    @pytest.mark.asyncio
    async def test_orchestrator_main_starts_provisioning_heartbeat(self, tmp_path: Path) -> None:
        """Startup runs the paired-install heartbeat as a background task and cancels it at shutdown."""
        reset_runtime_state()
        runtime_paths = self._runtime_paths(tmp_path)
        heartbeat_paths: list[RuntimePaths] = []
        heartbeat_started = asyncio.Event()
        heartbeat_cancelled = asyncio.Event()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.stop = AsyncMock()

        async def _heartbeat(paths: RuntimePaths) -> None:
            heartbeat_paths.append(paths)
            heartbeat_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                heartbeat_cancelled.set()
                raise

        async def _start() -> None:
            await asyncio.wait_for(heartbeat_started.wait(), timeout=1)
            msg = "stop after heartbeat start"
            raise RuntimeError(msg)

        mock_orchestrator.start = AsyncMock(side_effect=_start)

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=AsyncMock()),
            patch("mindroom.orchestrator.run_provisioning_heartbeat", side_effect=_heartbeat),
            pytest.raises(RuntimeError, match="stop after heartbeat start"),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        # Without the API the default broker is off, so the runtime carries that setting from then on.
        assert heartbeat_paths == [
            replace(runtime_paths, process_env={**runtime_paths.process_env, "MINDROOM_EGRESS_BROKER_PORT": "off"}),
        ]
        assert heartbeat_cancelled.is_set()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("process_env", "expected_tasks"),
        [
            ({}, ["heap_refreeze"]),
            ({"MINDROOM_HEAP_PROBE_INTERVAL_SECONDS": "60"}, ["heap_refreeze", "heap_type_probe"]),
            ({"MINDROOM_HEAP_REFREEZE_INTERVAL_SECONDS": "0"}, []),
        ],
    )
    async def test_orchestrator_main_starts_heap_tasks_and_cancels_them_at_shutdown(
        self,
        tmp_path: Path,
        process_env: dict[str, str],
        expected_tasks: list[str],
    ) -> None:
        """The hourly refreeze runs by default, the probe only when opted in, and runtime cleanup cancels both."""
        reset_runtime_state()
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=process_env,
        )
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=RuntimeError("stop after auxiliary start"))
        mock_orchestrator.stop = AsyncMock()
        started_tasks: list[asyncio.Task[None]] = []

        def _start_heap_tasks(
            paths: RuntimePaths,
            *,
            runtime_ready: Callable[[], Awaitable[object]],
        ) -> list[asyncio.Task[None]]:
            assert runtime_ready == mock_orchestrator.wait_until_runtime_ready
            tasks = start_heap_tasks(paths, runtime_ready=runtime_ready)
            started_tasks.extend(tasks)
            return tasks

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=AsyncMock()),
            patch("mindroom.orchestrator.start_heap_tasks", side_effect=_start_heap_tasks),
            pytest.raises(RuntimeError, match="stop after auxiliary start"),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        assert [task.get_name() for task in started_tasks] == expected_tasks
        assert all(task.cancelled() for task in started_tasks)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "env_name",
        ["MINDROOM_HEAP_PROBE_INTERVAL_SECONDS", "MINDROOM_HEAP_REFREEZE_INTERVAL_SECONDS"],
    )
    async def test_orchestrator_main_rejects_invalid_heap_interval_before_starting_auxiliary_tasks(
        self,
        tmp_path: Path,
        env_name: str,
    ) -> None:
        """An invalid heap task interval fails startup before any watcher or heartbeat task exists to leak."""
        reset_runtime_state()
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env={env_name: "30"},
        )
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.stop = AsyncMock()
        run_auxiliary = AsyncMock()
        heartbeat = AsyncMock()

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=run_auxiliary),
            patch("mindroom.orchestrator.run_provisioning_heartbeat", new=heartbeat),
            pytest.raises(ValueError, match=env_name),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        run_auxiliary.assert_not_called()
        heartbeat.assert_not_called()

    @pytest.mark.asyncio
    async def test_orchestrator_main_cleanup_survives_failed_heartbeat(self, tmp_path: Path) -> None:
        """A failed heartbeat is logged when it dies, then neither skips cleanup nor replaces the runtime's error."""
        reset_runtime_state()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.stop = AsyncMock()
        shutdown_worker_manager = MagicMock()
        background_logger = MagicMock()
        failure_logged = asyncio.Event()
        background_logger.exception.side_effect = lambda *_args, **_kwargs: failure_logged.set()

        async def _heartbeat(_paths: RuntimePaths) -> None:
            msg = "stale SSL_CERT_FILE"
            raise FileNotFoundError(msg)

        async def _start() -> None:
            await asyncio.wait_for(failure_logged.wait(), timeout=1)
            assert not shutdown_worker_manager.called
            msg = "orchestrator failed"
            raise RuntimeError(msg)

        mock_orchestrator.start = AsyncMock(side_effect=_start)

        with (
            patch("mindroom.background_tasks.logger", new=background_logger),
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=AsyncMock()),
            patch("mindroom.orchestrator.run_provisioning_heartbeat", side_effect=_heartbeat),
            patch("mindroom.orchestrator.shutdown_primary_worker_manager", new=shutdown_worker_manager),
            pytest.raises(RuntimeError, match="orchestrator failed"),
        ):
            await main(log_level="INFO", runtime_paths=self._runtime_paths(tmp_path), api=False)

        background_logger.exception.assert_called_once_with(
            "Background task failed",
            task_name="provisioning_heartbeat",
            error="stale SSL_CERT_FILE",
        )
        mock_orchestrator.stop.assert_awaited_once()
        shutdown_worker_manager.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_orchestrator_main_commits_runtime_storage_root_before_logging_and_storage_setup(
        self,
        tmp_path: Path,
    ) -> None:
        """Direct orchestrator callers should get the same storage-root contract as the CLI wrapper."""
        reset_runtime_state()
        runtime_storage = tmp_path / "runtime-storage"
        observed_logging_root: Path | None = None
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=RuntimeError("stop after storage capture"))
        mock_orchestrator.stop = AsyncMock()

        def _capture_logging(*, level: str, runtime_paths: RuntimePaths) -> None:
            del level
            nonlocal observed_logging_root
            observed_logging_root = runtime_paths.storage_root

        with (
            patch("mindroom.orchestrator.setup_logging", side_effect=_capture_logging),
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            pytest.raises(RuntimeError, match="stop after storage capture"),
        ):
            await main(log_level="INFO", runtime_paths=self._runtime_paths(runtime_storage), api=False)

        assert observed_logging_root == runtime_storage.resolve()
        assert runtime_storage.resolve().is_dir()

    @pytest.mark.asyncio
    async def test_orchestrator_main_offloads_storage_stamp(
        self,
        tmp_path: Path,
    ) -> None:
        """Final storage stamping must not block the event loop."""
        runtime_paths = self._runtime_paths(tmp_path)
        storage_path = runtime_paths.storage_root
        event_loop_thread_id = threading.get_ident()
        setup_thread_ids: list[int] = []
        events: list[str] = []
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=RuntimeError("stop after setup"))
        mock_orchestrator.stop = AsyncMock()
        stall_detector = MagicMock()

        def _record_stamp(*_args: object, **_kwargs: object) -> tuple[()]:
            setup_thread_ids.append(threading.get_ident())
            events.append("stamp")
            return ()

        def _construct_orchestrator(*_args: object, **_kwargs: object) -> MagicMock:
            assert storage_path.is_dir()
            events.append("orchestrator")
            return mock_orchestrator

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.finalize_storage_format", side_effect=_record_stamp),
            patch("mindroom.orchestrator.reset_primary_worker_manager"),
            patch(
                "mindroom.orchestrator.start_event_loop_stall_detector",
                return_value=stall_detector,
            ) as start_detector,
            patch("mindroom.orchestrator._MultiAgentOrchestrator", side_effect=_construct_orchestrator),
            _startup_config_loaded(),
            pytest.raises(RuntimeError, match="stop after setup"),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        start_detector.assert_called_once_with(runtime_paths)
        assert events == ["orchestrator", "stamp"]
        assert len(setup_thread_ids) == 1
        assert setup_thread_ids[0] != event_loop_thread_id
        stall_detector.stop.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_orchestrator_main_drains_cancelled_initial_setup_before_cleanup(self, tmp_path: Path) -> None:
        """Cancellation must not let teardown overtake the active setup worker."""
        reset_runtime_state()
        setup_started = threading.Event()
        release_setup = threading.Event()
        events: list[str] = []
        runtime_paths = self._runtime_paths(tmp_path)

        def _blocked_setup(runtime_paths: RuntimePaths) -> None:
            assert runtime_paths is not None
            events.append("setup_started")
            setup_started.set()
            assert release_setup.wait(SETTLE_TIMEOUT_SECONDS)
            events.append("setup_finished")

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.reset_primary_worker_manager"),
            patch("mindroom.orchestrator.start_event_loop_stall_detector", return_value=MagicMock()),
            patch(
                "mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts",
                side_effect=_blocked_setup,
            ),
            patch(
                "mindroom.orchestrator.shutdown_primary_worker_manager",
                side_effect=lambda: events.append("cleanup"),
            ),
        ):
            main_task = asyncio.create_task(main(log_level="INFO", runtime_paths=runtime_paths, api=False))
            try:
                assert await asyncio.to_thread(setup_started.wait, SETTLE_TIMEOUT_SECONDS)
                main_task.cancel()
                await asyncio.sleep(0)
                assert not main_task.done()
                assert events == ["setup_started"]
            finally:
                release_setup.set()

            with pytest.raises(asyncio.CancelledError):
                await main_task

        assert events == ["setup_started", "setup_finished", "cleanup"]

    @pytest.mark.asyncio
    async def test_orchestrator_main_shuts_down_primary_worker_manager(self, tmp_path: Path) -> None:
        """The orchestrator should clear stale workers before startup and shut them down on exit."""
        reset_runtime_state()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=asyncio.CancelledError())
        mock_orchestrator.stop = AsyncMock()
        mock_orchestrator.running = False
        shutdown_calls: list[dict[str, object]] = []

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        runtime_paths = self._runtime_paths(tmp_path)
        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.reset_primary_worker_manager") as mock_reset_worker_manager,
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            patch(
                "mindroom.orchestrator.shutdown_primary_worker_manager",
                side_effect=lambda **kwargs: shutdown_calls.append(kwargs),
            ),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        mock_reset_worker_manager.assert_called_once_with()
        assert shutdown_calls == [{}]
        mock_orchestrator.stop.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_orchestrator_main_shuts_down_primary_worker_manager_when_initial_setup_fails(
        self,
        tmp_path: Path,
    ) -> None:
        """Startup failures before orchestrator creation should still shut down worker managers."""
        reset_runtime_state()
        shutdown_calls: list[dict[str, object]] = []
        runtime_paths = self._runtime_paths(tmp_path)

        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch(
                "mindroom.orchestration.storage_preparation.retire_state_root_worker_mounts",
                side_effect=RuntimeError("boom"),
            ),
            patch("mindroom.orchestrator.reset_primary_worker_manager") as mock_reset_worker_manager,
            patch("mindroom.orchestrator._MultiAgentOrchestrator") as mock_orchestrator_cls,
            patch(
                "mindroom.orchestrator.shutdown_primary_worker_manager",
                side_effect=lambda **kwargs: shutdown_calls.append(kwargs),
            ),
            pytest.raises(RuntimeError, match="boom"),
        ):
            await main(
                log_level="INFO",
                runtime_paths=runtime_paths,
                api=False,
            )

        mock_reset_worker_manager.assert_called_once_with()
        assert shutdown_calls == [{}]
        mock_orchestrator_cls.assert_not_called()

    @pytest.mark.asyncio
    async def test_orchestrator_main_shuts_down_primary_worker_manager_when_stop_fails(self, tmp_path: Path) -> None:
        """Shutdown failures should still attempt primary worker manager shutdown."""
        reset_runtime_state()
        mock_orchestrator = _mock_runtime_orchestrator()
        mock_orchestrator.start = AsyncMock(side_effect=asyncio.CancelledError())
        mock_orchestrator.stop = AsyncMock(side_effect=RuntimeError("stop boom"))
        mock_orchestrator.running = False
        shutdown_calls: list[dict[str, object]] = []

        async def _blocked_auxiliary_task(*_args: object, **_kwargs: object) -> None:
            await asyncio.Event().wait()

        runtime_paths = self._runtime_paths(tmp_path)
        with (
            patch("mindroom.orchestrator.setup_logging"),
            patch("mindroom.orchestrator.reset_primary_worker_manager") as mock_reset_worker_manager,
            patch("mindroom.orchestrator._MultiAgentOrchestrator", return_value=mock_orchestrator),
            _startup_config_loaded(),
            patch("mindroom.orchestrator._run_auxiliary_task_forever", new=_blocked_auxiliary_task),
            patch(
                "mindroom.orchestrator.shutdown_primary_worker_manager",
                side_effect=lambda **kwargs: shutdown_calls.append(kwargs),
            ),
            pytest.raises(RuntimeError, match="stop boom"),
        ):
            await main(log_level="INFO", runtime_paths=runtime_paths, api=False)

        mock_reset_worker_manager.assert_called_once_with()
        assert shutdown_calls == [{}]
        mock_orchestrator.stop.assert_awaited_once()


@asynccontextmanager
async def _self_signed_matrix_server(tmp_path: Path) -> AsyncIterator[tuple[str, Path]]:
    """Serve a minimal Matrix `/versions` response over TLS with a self-signed certificate for 127.0.0.1."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    certificate_path = tmp_path / "cert.pem"
    key_path = tmp_path / "key.pem"
    certificate_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(certificate_path, key_path)
    body = b'{"versions": ["v1.11"]}'

    async def _answer_versions(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
            + f"Content-Length: {len(body)}\r\n\r\n".encode()
            + body,
        )
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(_answer_versions, "127.0.0.1", 0, ssl=server_context)
    async with server:
        yield f"https://127.0.0.1:{server.sockets[0].getsockname()[1]}", certificate_path


class TestMultiAgentOrchestrator:
    """Test cases for MultiAgentOrchestrator class."""

    @pytest.mark.asyncio
    async def test_orchestrator_initialization(self, tmp_path: Path) -> None:
        """Test MultiAgentOrchestrator initialization."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
        assert orchestrator.agent_bots == {}
        assert not orchestrator.running

    @pytest.mark.asyncio
    async def test_ensure_room_invitations_invites_authorized_users(self, tmp_path: Path) -> None:
        """Default and room-specific invite users should be invited to managed rooms."""
        config = _runtime_bound_config(
            Config(
                room_defaults={"invite_users": ["@alice:localhost"]},
                rooms={
                    "room1": {"invite_users": ["@alice:localhost", "@bob:localhost"]},
                    "room2": {},
                },
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["room1", "room2"],
                    ),
                },
            ),
            tmp_path,
        )
        state = MatrixState.load(runtime_paths=runtime_paths_for(config))
        state.add_room("room1", "!room1:localhost", "#room1:localhost", "Room 1")
        state.add_room("room2", "!room2:localhost", "#room2:localhost", "Room 2")
        save_matrix_state(state, runtime_paths_for(config))
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})

        room_members = {
            "!room1:localhost": {"@mindroom_general:localhost", "@mindroom_router:localhost"},
            "!room2:localhost": {"@mindroom_general:localhost", "@mindroom_router:localhost"},
        }

        async def mock_get_room_members(_client: AsyncMock, room_id: str) -> set[str]:
            return room_members[room_id]

        mock_invite = AsyncMock(return_value=True)

        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=list(room_members))),
            patch("mindroom.orchestration.rooms.get_room_members", side_effect=mock_get_room_members),
            patch("mindroom.orchestration.rooms.invite_to_room", mock_invite),
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        invited_users_by_room = {(call.args[1], call.args[2]) for call in mock_invite.await_args_list}
        assert invited_users_by_room == {
            ("!room1:localhost", "@alice:localhost"),
            ("!room2:localhost", "@alice:localhost"),
            ("!room1:localhost", "@bob:localhost"),
        }

    @pytest.mark.asyncio
    async def test_membership_schema_invites_only_effective_room_invite_users(self, tmp_path: Path) -> None:
        """Unrelated membership authorities must never become room invitation candidates."""
        config = _runtime_bound_config(
            Config.model_validate(
                {
                    "administrators": ["@platform-admin:localhost"],
                    "room_defaults": {"invite_users": ["@default:localhost"]},
                    "rooms": {
                        "one": {
                            "invite_users": ["@one:localhost"],
                            "admins": ["@room-admin:localhost"],
                        },
                        "two": {"invite_users": []},
                    },
                    "agents": {
                        "general": {
                            "display_name": "GeneralAgent",
                            "rooms": ["one", "two"],
                            "access": {"users": ["@responder-user:localhost"]},
                            "credential_managers": ["@credential-manager:localhost"],
                        },
                    },
                },
            ),
            tmp_path,
        )
        state = MatrixState.load(runtime_paths=runtime_paths_for(config))
        state.add_room("one", "!room1:localhost", "#one:localhost", "One")
        state.add_room("two", "!room2:localhost", "#two:localhost", "Two")
        save_matrix_state(state, runtime_paths_for(config))
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})
        room_members = {
            "!room1:localhost": {"@mindroom_router:localhost"},
            "!room2:localhost": {"@mindroom_router:localhost"},
        }

        async def mock_get_room_members(_client: AsyncMock, room_id: str) -> set[str]:
            return room_members[room_id]

        mock_invite = AsyncMock(return_value=True)
        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=list(room_members))),
            patch("mindroom.orchestration.rooms.get_room_members", side_effect=mock_get_room_members),
            patch("mindroom.orchestration.rooms.invite_to_room", mock_invite),
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        invited_users_by_room = {(call.args[1], call.args[2]) for call in mock_invite.await_args_list}
        assert invited_users_by_room == {
            ("!room1:localhost", "@one:localhost"),
            ("!room1:localhost", "@mindroom_general:localhost"),
            ("!room2:localhost", "@mindroom_general:localhost"),
        }

    @pytest.mark.asyncio
    async def test_membership_space_invitees_do_not_receive_admin_power(self, tmp_path: Path) -> None:
        """Invitation intent must remain separate from root Space Matrix power."""
        config = _runtime_bound_config(
            Config.model_validate(
                {
                    "rooms": {"one": {"invite_users": ["@member:localhost"]}},
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        router_bot.client.room_get_state.return_value = nio.RoomGetStateResponse([], "!space:localhost")
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot})

        with (
            patch(
                "mindroom.orchestration.rooms.ensure_root_space",
                new=AsyncMock(return_value="!space:localhost"),
            ) as ensure,
            patch("mindroom.orchestration.rooms.invite_to_room", new=AsyncMock(return_value=True)) as invite,
        ):
            await orchestrator._rooms.link_root_space({"one": "!one:localhost"})

        assert ensure.await_args.kwargs["admin_user_ids"] == set()
        invite.assert_awaited_once_with(router_bot.client, "!space:localhost", "@member:localhost")

    @pytest.mark.asyncio
    async def test_ensure_room_invitations_does_not_expand_responder_access_grants(
        self,
        tmp_path: Path,
    ) -> None:
        """Responder access users must not become room invitation candidates."""
        config = _runtime_bound_config(
            Config(
                room_defaults={"invite_users": ["@alice:localhost"]},
                rooms={"room1": {}, "room2": {}},
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["room1", "room2"],
                        access={"users": ["@bob:localhost"]},
                    ),
                },
            ),
            tmp_path,
        )
        state = MatrixState.load(runtime_paths=runtime_paths_for(config))
        state.add_room("room1", "!room1:localhost", "#room1:localhost", "Room 1")
        state.add_room("room2", "!room2:localhost", "#room2:localhost", "Room 2")
        save_matrix_state(state, runtime_paths_for(config))
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})

        room_members = {
            "!room1:localhost": {"@mindroom_general:localhost", "@mindroom_router:localhost"},
            "!room2:localhost": {"@mindroom_general:localhost", "@mindroom_router:localhost"},
        }

        async def mock_get_room_members(_client: AsyncMock, room_id: str) -> set[str]:
            return room_members[room_id]

        mock_invite = AsyncMock(return_value=True)

        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=list(room_members))),
            patch("mindroom.orchestration.rooms.get_room_members", side_effect=mock_get_room_members),
            patch("mindroom.orchestration.rooms.invite_to_room", mock_invite),
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        invited_users_by_room = {(call.args[1], call.args[2]) for call in mock_invite.await_args_list}
        assert invited_users_by_room == {
            ("!room1:localhost", "@alice:localhost"),
            ("!room2:localhost", "@alice:localhost"),
        }

    @pytest.mark.asyncio
    async def test_ensure_room_invitations_skips_room_when_members_fetch_fails(self, tmp_path: Path) -> None:
        """A failed membership fetch must skip that room instead of inviting everyone into it."""
        config = _runtime_bound_config(
            Config(
                room_defaults={"invite_users": ["@alice:localhost"]},
                rooms={"room1": {}, "room2": {}},
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["room1", "room2"],
                    ),
                },
                mindroom_user={"username": "mindroom_user", "display_name": "MindRoomUser"},
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})

        state = MatrixState.load(runtime_paths=orchestrator.runtime_paths)
        state.add_account(INTERNAL_USER_ACCOUNT_KEY, "mindroom_user", "internal-password")
        state.add_room("room1", "!room1:localhost", "#room1:localhost", "Room 1")
        state.add_room("room2", "!room2:localhost", "#room2:localhost", "Room 2")
        save_matrix_state(state, orchestrator.runtime_paths)

        room_members: dict[str, set[str] | None] = {
            "!room1:localhost": None,
            "!room2:localhost": {"@mindroom_general:localhost", "@mindroom_router:localhost"},
        }

        async def mock_get_room_members(_client: AsyncMock, room_id: str) -> set[str] | None:
            return room_members[room_id]

        mock_invite = AsyncMock(return_value=True)

        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=list(room_members))),
            patch("mindroom.orchestration.rooms.get_room_members", side_effect=mock_get_room_members),
            patch("mindroom.orchestration.rooms.invite_to_room", mock_invite),
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        invited_users_by_room = {(call.args[1], call.args[2]) for call in mock_invite.await_args_list}
        assert invited_users_by_room == {
            ("!room2:localhost", "@mindroom_user:localhost"),
            ("!room2:localhost", "@alice:localhost"),
        }

    @pytest.mark.asyncio
    async def test_ensure_room_invitations_invites_authorized_users_to_standalone_rooms(
        self,
        tmp_path: Path,
    ) -> None:
        """Managed rooms without responders should still invite authorized users."""
        config = _runtime_bound_config(
            Config(
                rooms={"lobby": {"display_name": "Lobby"}},
                room_defaults={"invite_users": ["@alice:localhost"]},
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})
        state = MatrixState.load(runtime_paths=orchestrator.runtime_paths)
        state.add_room("lobby", "!room1:localhost", "#lobby:localhost", "Lobby")
        save_matrix_state(state, orchestrator.runtime_paths)

        async def mock_get_room_members(_client: AsyncMock, _room_id: str) -> set[str]:
            return {"@mindroom_router:localhost"}

        mock_invite = AsyncMock(return_value=True)

        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=["!room1:localhost"])),
            patch("mindroom.orchestration.rooms.get_room_members", side_effect=mock_get_room_members),
            patch("mindroom.orchestration.rooms.invite_to_room", mock_invite),
            patch("mindroom.orchestration.rooms.configured_bot_user_ids_for_room", return_value=set()),
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        mock_invite.assert_awaited_once_with(router_bot.client, "!room1:localhost", "@alice:localhost")

    @pytest.mark.asyncio
    async def test_ensure_room_invitations_skips_internal_user_when_unconfigured(self, tmp_path: Path) -> None:
        """When mindroom_user is unset, stale internal account credentials must not trigger invites."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["!room1:localhost"],
                    ),
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})

        state = MatrixState.load(runtime_paths=orchestrator.runtime_paths)
        state.add_account(INTERNAL_USER_ACCOUNT_KEY, "legacy_internal_user", "legacy-password")
        save_matrix_state(state, orchestrator.runtime_paths)

        async def mock_get_room_members(_client: AsyncMock, _room_id: str) -> set[str]:
            return {"@mindroom_general:localhost", "@mindroom_router:localhost"}

        mock_invite = AsyncMock(return_value=True)

        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=["!room1:localhost"])),
            patch("mindroom.orchestration.rooms.get_room_members", side_effect=mock_get_room_members),
            patch("mindroom.orchestration.rooms.invite_to_room", mock_invite),
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        mock_invite.assert_not_called()

    @pytest.mark.asyncio
    async def test_ensure_room_invitations_ignores_persisted_ad_hoc_invited_rooms(self, tmp_path: Path) -> None:
        """Persisted ad-hoc invites must not leak into normal invitation fan-out."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["!managed:localhost"],
                    ),
                },
            ),
            tmp_path,
        )
        runtime_paths = runtime_paths_for(config)
        ledger_path = invited_rooms_path(runtime_paths, "general")
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        ledger_path.write_text('[\n  "!ad-hoc:localhost"\n]\n', encoding="utf-8")

        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.client = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})

        with (
            patch("mindroom.constants.runtime_matrix_homeserver", return_value="http://localhost:8008"),
            patch("mindroom.orchestration.rooms.get_joined_rooms", new=AsyncMock(return_value=["!ad-hoc:localhost"])),
            patch("mindroom.orchestration.rooms.get_room_members", new=AsyncMock()) as mock_get_room_members,
            patch("mindroom.orchestration.rooms.invite_to_room", AsyncMock()) as mock_invite,
        ):
            await orchestrator._rooms._ensure_room_invitations({})

        mock_get_room_members.assert_not_awaited()
        mock_invite.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_setup_rooms_and_memberships_skips_internal_user_join_when_unconfigured(self, tmp_path: Path) -> None:
        """When mindroom_user is unset, orchestrator should not attempt internal-user room joins."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["lobby"],
                    ),
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        bot = AsyncMock()
        bot.agent_name = "general"
        bot.rooms = []
        bot.ensure_rooms = AsyncMock()

        with (
            patch.object(orchestrator._rooms, "ensure_rooms_exist", new=AsyncMock()),
            patch.object(orchestrator._rooms, "_ensure_room_invitations", new=AsyncMock()),
            patch.object(
                orchestrator,
                "refresh_agent_reply_memberships",
                new=AsyncMock(),
            ) as mock_refresh_agent_reply_memberships,
            patch("mindroom.orchestration.rooms.get_rooms_for_entity", return_value=["lobby"]),
            patch("mindroom.orchestration.rooms.resolve_room_aliases", return_value=["!room1:localhost"]),
            patch(
                "mindroom.orchestration.rooms.load_rooms",
                return_value={"lobby": MagicMock(room_id="!room1:localhost")},
            ),
            patch("mindroom.orchestration.rooms.ensure_user_in_rooms", new=AsyncMock()) as mock_ensure_user_in_rooms,
        ):
            await orchestrator._rooms.setup([bot])

        assert bot.rooms == ["!room1:localhost"]
        mock_ensure_user_in_rooms.assert_not_awaited()
        assert bot.ensure_rooms.await_count == 1
        mock_refresh_agent_reply_memberships.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_setup_rooms_and_memberships_invites_and_joins_once(self, tmp_path: Path) -> None:
        """Order router membership first instead of replaying invitations and joins."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["lobby"],
                    ),
                },
                mindroom_user={"username": "mindroom_user", "display_name": "MindRoomUser"},
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = AsyncMock()
        router_bot.agent_name = ROUTER_AGENT_NAME
        router_bot.rooms = []
        router_bot.ensure_rooms = AsyncMock()

        general_bot = AsyncMock()
        general_bot.agent_name = "general"
        general_bot.rooms = []
        general_bot.ensure_rooms = AsyncMock()

        with (
            patch.object(orchestrator._rooms, "ensure_rooms_exist", new=AsyncMock()),
            patch.object(orchestrator._rooms, "_ensure_room_invitations", new=AsyncMock()) as mock_invitations,
            patch("mindroom.orchestration.rooms.get_rooms_for_entity", return_value=["lobby"]),
            patch("mindroom.orchestration.rooms.resolve_room_aliases", return_value=["!room1:localhost"]),
            patch(
                "mindroom.orchestration.rooms.load_rooms",
                return_value={"lobby": MagicMock(room_id="!room1:localhost")},
            ),
            patch("mindroom.orchestration.rooms.ensure_user_in_rooms", new=AsyncMock()) as mock_ensure_user_in_rooms,
        ):
            await orchestrator._rooms.setup([router_bot, general_bot])

        assert router_bot.rooms == ["!room1:localhost"]
        assert general_bot.rooms == ["!room1:localhost"]
        assert router_bot.ensure_rooms.await_count == 1
        assert general_bot.ensure_rooms.await_count == 1
        assert mock_invitations.await_count == 1
        assert mock_ensure_user_in_rooms.await_count == 1

    @pytest.mark.asyncio
    async def test_setup_rooms_and_memberships_reconciles_once_after_router_joins(
        self,
        tmp_path: Path,
    ) -> None:
        """Private rooms are reconciled once, after the router can administer them."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="GeneralAgent",
                        rooms=["lobby"],
                    ),
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=config)

        router_joined = False
        reconciliation_join_states: list[bool] = []

        async def record_room_reconciliation(*_args: object) -> dict:
            reconciliation_join_states.append(router_joined)
            return {}

        async def router_join_rooms() -> None:
            nonlocal router_joined
            router_joined = True

        router_bot = AsyncMock()
        router_bot.agent_name = ROUTER_AGENT_NAME
        router_bot.rooms = []
        router_bot.ensure_rooms = AsyncMock(side_effect=router_join_rooms)

        general_bot = AsyncMock()
        general_bot.agent_name = "general"
        general_bot.rooms = []
        general_bot.ensure_rooms = AsyncMock()

        with (
            patch.object(
                orchestrator._rooms,
                "ensure_rooms_exist",
                new=AsyncMock(return_value={"lobby": "!room1:localhost"}),
            ),
            patch.object(orchestrator._rooms, "owner_client", new=MagicMock(return_value=AsyncMock())),
            patch.object(orchestrator._rooms, "link_root_space", new=AsyncMock()),
            patch.object(orchestrator._rooms, "ensure_server_emoji_room", new=AsyncMock()),
            patch("mindroom.orchestration.rooms.reconcile_managed_rooms", new=record_room_reconciliation),
            patch.object(orchestrator._rooms, "_ensure_room_invitations", new=AsyncMock()),
            patch("mindroom.orchestration.rooms.get_rooms_for_entity", return_value=["lobby"]),
            patch("mindroom.orchestration.rooms.resolve_room_aliases", return_value=["!room1:localhost"]),
            patch(
                "mindroom.orchestration.rooms.load_rooms",
                return_value={"lobby": MagicMock(room_id="!room1:localhost")},
            ),
            patch("mindroom.orchestration.rooms.ensure_user_in_rooms", new=AsyncMock()),
        ):
            await orchestrator._rooms.setup([router_bot, general_bot])

        assert reconciliation_join_states == [True]
        assert router_bot.ensure_rooms.await_count == 1
        assert general_bot.ensure_rooms.await_count == 1

    def test_a_reload_published_while_shutdown_began_keeps_every_live_bots_hooks(self, tmp_path: Path) -> None:
        """Shutdown ends only the runtime's own hooks, so a reload publishing during it cannot blank the bots'."""
        config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        registry = HookRegistry.from_plugins([])
        orchestrator.hook_registry_state.registry = registry
        bot_hooks = orchestrator.hook_registry_state.lifetime()
        orchestrator._hook_lifetime.end()

        orchestrator._publish_config(ConfigUpdatePlan(new_config=config), None)

        assert bot_hooks.registry is registry

    @pytest.mark.asyncio
    async def test_reconcile_post_update_rooms_links_the_root_space_after_a_space_change(
        self,
        tmp_path: Path,
    ) -> None:
        """A root-space edit alone links the managed rooms into the space without room setup or bot restarts."""
        config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        plan = ConfigUpdatePlan(new_config=config, matrix_space_changed=True)

        with (
            patch.object(
                orchestrator._rooms,
                "ensure_rooms_exist",
                new=AsyncMock(return_value={"lobby": "!room1:localhost"}),
            ) as ensure_rooms,
            patch.object(orchestrator._rooms, "link_root_space", new=AsyncMock()) as ensure_space,
        ):
            await orchestrator._reconcile_post_update_rooms(plan, changed_entities=set())

        ensure_rooms.assert_awaited_once_with()
        ensure_space.assert_awaited_once_with({"lobby": "!room1:localhost"})

    @pytest.mark.asyncio
    async def test_reconcile_post_update_rooms_sets_up_live_room_changes(
        self,
        tmp_path: Path,
    ) -> None:
        """Room-only edits should reconcile the affected live bots without replacement."""
        config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        router_bot = MagicMock(running=True)
        general_bot = MagicMock(running=True)
        install_bots(
            orchestrator,
            {
                ROUTER_AGENT_NAME: router_bot,
                "general": general_bot,
            },
        )
        plan = ConfigUpdatePlan(
            new_config=config,
            restart=set(),
            start=set(),
            remove=set(),
            mindroom_user_changed=False,
            room_access_changed=False,
            matrix_space_changed=False,
            authorization_changed=False,
            reconcile_rooms={ROUTER_AGENT_NAME, "general"},
        )

        with patch.object(orchestrator._rooms, "setup", new=AsyncMock()) as setup_rooms:
            await orchestrator._reconcile_post_update_rooms(plan, changed_entities=set())

        setup_rooms.assert_awaited_once()
        assert set(setup_rooms.await_args.args[0]) == {router_bot, general_bot}

    @pytest.mark.asyncio
    async def test_reconcile_post_update_rooms_preserves_classic_receive_loop(
        self,
        tmp_path: Path,
    ) -> None:
        """Room-only edits reconcile membership without restarting Classic sync."""
        config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        router_bot = MagicMock(agent_name=ROUTER_AGENT_NAME, config=config, running=True)
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot})
        plan = ConfigUpdatePlan(
            new_config=config,
            restart=set(),
            start=set(),
            remove=set(),
            mindroom_user_changed=False,
            room_access_changed=False,
            matrix_space_changed=False,
            authorization_changed=False,
            reconcile_rooms={ROUTER_AGENT_NAME},
        )

        with (
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator.fleet, "stop", new=AsyncMock()) as stop,
            patch.object(orchestrator.fleet, "start_sync") as start_sync,
        ):
            await orchestrator._reconcile_post_update_rooms(plan, changed_entities=set())

        stop.assert_not_awaited()
        start_sync.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("calls_enabled", "dependencies_available", "import_error"),
        [
            (False, True, None),
            (True, False, None),
            (True, True, None),
            (True, True, ImportError),
            (True, True, RuntimeError),
        ],
    )
    async def test_orchestrator_initialize_uses_custom_config_path(
        self,
        tmp_path: Path,
        calls_enabled: bool,
        dependencies_available: bool,
        import_error: type[Exception] | None,
    ) -> None:
        """Load the owned config, prepare optional call SDKs, and freeze the startup heap before creating bots."""
        config_path = tmp_path / "custom-config.yaml"
        # A realtime call agent runs LiveKit in this process, so startup loads its plugins.
        mock_config = _runtime_bound_config(
            Config(
                server_emoji={"enabled": True},
                agents={"caller": AgentConfig(display_name="Caller", role="Voice agent")},
                router=RouterConfig(model="default"),
                calls=CallsConfig(
                    enabled=calls_enabled,
                    profiles={
                        "realtime": RealtimeCallProfile(
                            backend="realtime",
                            model="gpt-realtime-2.1",
                            credentials_service="openai",
                            voice="marin",
                        ),
                    },
                    agents={"caller": "realtime"},
                ),
            ),
            tmp_path,
        )
        call_import_threads: list[threading.Thread] = []
        original_import = builtins.__import__

        def record_import(name: str, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            if name == "livekit.plugins":
                call_import_threads.append(threading.current_thread())
                if import_error is not None:
                    msg = "Broken optional call plugin"
                    raise import_error(msg)
            return original_import(name, *args, **kwargs)

        freezes: list[None] = []

        def create_bot(*_args: object, **_kwargs: object) -> None:
            assert freezes == [None]
            assert call_import_threads == (
                [threading.main_thread()] if calls_enabled and dependencies_available else []
            )

        with (
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch(
                "mindroom.orchestrator.prepare_managed_accounts",
                new=AsyncMock(
                    return_value={
                        ROUTER_AGENT_NAME: AgentMatrixUser(
                            agent_name=ROUTER_AGENT_NAME,
                            user_id="@mindroom_router:localhost",
                            display_name="Router",
                            password=TEST_PASSWORD,
                        ),
                        "caller": AgentMatrixUser(
                            agent_name="caller",
                            user_id="@mindroom_caller:localhost",
                            display_name="Caller",
                            password=TEST_PASSWORD,
                        ),
                    },
                ),
            ),
            patch("mindroom.orchestrator.create_bot_for_entity", side_effect=create_bot) as create_managed_bot,
            patch(
                "mindroom.matrix_rtc.call_manager.matrix_calls_dependencies_available",
                return_value=dependencies_available,
            ),
            patch("builtins.__import__", new=record_import),
            patch("mindroom.orchestrator.freeze_startup_heap", side_effect=lambda: freezes.append(None)),
            capture_logs() as logs,
        ):
            orchestrator = _MultiAgentOrchestrator(
                runtime_paths=resolve_runtime_paths(
                    config_path=config_path,
                    storage_path=tmp_path,
                    process_env={},
                ),
                config=mock_config,
            )
            with patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock()) as sync_mcp:
                await orchestrator.initialize()

        sync_mcp.assert_awaited_once_with(mock_config)
        assert create_managed_bot.call_count == 2
        assert any(log["event"] == "calls_dependency_preload_failed" for log in logs) is (import_error is not None)

    @pytest.mark.asyncio
    async def test_initialize_does_not_activate_hook_runtime_before_user_account_succeeds(
        self,
        tmp_path: Path,
    ) -> None:
        """Startup must not swap the live hook runtime before user-account prep succeeds."""
        config = _mock_cfg()
        config.agents = {}
        config.teams = {}
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=config)
        initial_hook_registry = orchestrator.hook_registry

        with (
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch(
                "mindroom.orchestrator.prepare_managed_accounts",
                new=AsyncMock(side_effect=RuntimeError("boom")),
            ),
            patch("mindroom.orchestrator.create_bot_for_entity") as mock_create_managed_bot,
            pytest.raises(RuntimeError, match="boom"),
        ):
            await orchestrator.initialize()

        assert orchestrator.hook_registry is initial_hook_registry
        assert orchestrator.scheduled_tasks.hooks.registry is initial_hook_registry
        mock_create_managed_bot.assert_not_called()

    @pytest.mark.asyncio
    async def test_orchestrator_start_sets_up_rooms_before_auxiliary_workers(self, tmp_path: Path) -> None:
        """Room creation/invites should happen before auxiliary runtime workers."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=_mock_cfg(source_fingerprint=None),
        )

        bot = MagicMock()
        bot.agent_name = "router"
        bot.start = AsyncMock()
        bot.recover_pending_turn_journal_events = AsyncMock()
        _bind_orderly_shutdown(bot)
        install_bots(orchestrator, {"router": bot})

        call_order: list[str] = []

        async def _wait_for_homeserver(*_args: object, **_kwargs: object) -> None:
            call_order.append("wait_for_homeserver")

        async def _setup_rooms(_: list[Any]) -> None:
            call_order.append("setup_rooms")

        async def _sync_runtime_support_services(*_args: object, **_kwargs: object) -> None:
            call_order.append("support_services")

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=_wait_for_homeserver),
            patch.object(orchestrator._rooms, "setup", side_effect=_setup_rooms),
            patch.object(orchestrator, "_sync_runtime_support_services", side_effect=_sync_runtime_support_services),
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            await _run_orchestrator_start_until_ready(
                orchestrator,
                wait_for_startup_maintenance=True,
            )

        assert call_order == ["wait_for_homeserver", "setup_rooms", "support_services"]
        bot.start.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_orchestrator_start_syncs_knowledge_watchers_after_runtime_starts(self, tmp_path: Path) -> None:
        """Normal startup should start watch-owned knowledge refresh after reply paths are live."""
        config = _mock_cfg(source_fingerprint=None)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=config)

        bot = MagicMock()
        bot.agent_name = "router"
        bot.start = AsyncMock()
        bot.recover_pending_turn_journal_events = AsyncMock()
        _bind_orderly_shutdown(bot)
        install_bots(orchestrator, {"router": bot})

        async def _sync_runtime_support_services(*args: object, **kwargs: object) -> None:
            assert orchestrator.running is True
            assert args == (config,)
            assert kwargs == {}

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(
                orchestrator,
                "_sync_runtime_support_services",
                side_effect=_sync_runtime_support_services,
            ) as sync_runtime_support_services,
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            await _run_orchestrator_start_until_ready(
                orchestrator,
                wait_for_startup_maintenance=True,
            )

        sync_runtime_support_services.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_orchestrator_start_discards_tool_approval_cards_on_router_ready(
        self,
        tmp_path: Path,
    ) -> None:
        """Router readiness should trigger Matrix-backed startup discard after room setup."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=_mock_cfg(source_fingerprint=None),
        )
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = [SimpleNamespace(timeout_days=10.0)]

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = False
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")

        async def _start_bot() -> bool:
            bot.running = True
            return True

        bot.start = AsyncMock(side_effect=_start_bot)
        bot.recover_pending_turn_journal_events = AsyncMock()
        _bind_orderly_shutdown(bot)

        async def _emit_bot_ready(_response: object) -> None:
            await orchestrator.handle_bot_ready(bot)

        bot._on_sync_response = AsyncMock(side_effect=_emit_bot_ready)
        install_bots(orchestrator, {"router": bot})

        call_order: list[str] = []
        startup_recovered = asyncio.Event()

        async def _wait_for_homeserver(*_args: object, **_kwargs: object) -> None:
            call_order.append("wait_for_homeserver")

        async def _setup_rooms(_: list[Any]) -> None:
            call_order.append("setup_rooms")

        async def _sync_runtime_support_services(*_: object, **__: object) -> None:
            call_order.append("support_services")

        async def _recover_approval_cards_on_startup() -> _ApprovalStartupSweep:
            call_order.append("startup_recovery")
            startup_recovered.set()
            return _ApprovalStartupSweep(discarded=2, failed=0)

        async def _sync_forever_with_restart(started_bot: object, *, on_session_poisoned: object = None) -> None:
            del on_session_poisoned
            await cast("Any", started_bot)._on_sync_response(MagicMock(spec=nio.SyncResponse))

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=_wait_for_homeserver),
            patch.object(orchestrator._rooms, "setup", side_effect=_setup_rooms),
            _mock_approval_recovery(
                orchestrator,
                side_effect=_recover_approval_cards_on_startup,
            ) as recover_approval_cards_on_startup,
            patch.object(orchestrator, "_sync_runtime_support_services", side_effect=_sync_runtime_support_services),
            patch.object(orchestrator._memory_auto_flush, "sync", new=AsyncMock()),
            patch(
                "mindroom.orchestration.entity_fleet.sync_forever_with_restart",
                side_effect=_sync_forever_with_restart,
            ),
        ):
            await _run_orchestrator_start_until_ready(
                orchestrator,
                wait_for_startup_maintenance=True,
            )
            await asyncio.wait_for(startup_recovered.wait(), timeout=1.0)

        assert call_order == [
            "wait_for_homeserver",
            "setup_rooms",
            "support_services",
            "startup_recovery",
        ]
        recover_approval_cards_on_startup.assert_awaited_once_with()
        bot.start.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_handle_bot_ready_skips_startup_recovery_for_non_router_bots(
        self,
        tmp_path: Path,
    ) -> None:
        """Only the router owns startup approval cleanup."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())

        bot = MagicMock()
        bot.agent_name = "code"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_code:localhost")

        with _mock_approval_recovery(orchestrator) as recover_approval_cards_on_startup:
            await orchestrator.handle_bot_ready(bot)

        recover_approval_cards_on_startup.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_approval_recovery_waits_for_runtime_support_before_startup_recovery(
        self,
        tmp_path: Path,
    ) -> None:
        """Router first sync alone must not discard startup approval cards before runtime support is ready."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = [SimpleNamespace(timeout_days=10.0)]

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        with _mock_approval_recovery(
            orchestrator,
            return_value=_ApprovalStartupSweep(discarded=1, failed=0),
        ) as recover_approval_cards_on_startup:
            orchestrator._approval_recovery.reset_startup_cleanup_gate()
            await orchestrator.handle_bot_ready(bot)
            recover_approval_cards_on_startup.assert_not_awaited()

            await orchestrator._approval_recovery.mark_startup_runtime_support_ready()

        recover_approval_cards_on_startup.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_approval_recovery_concurrent_startup_gates_discard_once(
        self,
        tmp_path: Path,
    ) -> None:
        """Router-ready and runtime-ready races must still run startup discard once."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        with _mock_approval_recovery(
            orchestrator,
            return_value=_ApprovalStartupSweep(discarded=1, failed=0),
        ) as recover_approval_cards_on_startup:
            orchestrator._approval_recovery.reset_startup_cleanup_gate()
            await asyncio.gather(
                orchestrator.handle_bot_ready(bot),
                orchestrator._approval_recovery.mark_startup_runtime_support_ready(),
            )

        recover_approval_cards_on_startup.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_approval_recovery_reset_allows_fresh_startup_recovery(
        self,
        tmp_path: Path,
    ) -> None:
        """A fresh runtime start must be able to run startup discard after the previous run did."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        with _mock_approval_recovery(
            orchestrator,
            return_value=_ApprovalStartupSweep(discarded=1, failed=0),
        ) as recover_approval_cards_on_startup:
            orchestrator._approval_recovery.reset_startup_cleanup_gate()
            await orchestrator.handle_bot_ready(bot)
            await orchestrator._approval_recovery.mark_startup_runtime_support_ready()

            orchestrator._approval_recovery.reset_startup_cleanup_gate()
            await orchestrator._approval_recovery.mark_startup_runtime_support_ready()
            await orchestrator.handle_bot_ready(bot)

        assert recover_approval_cards_on_startup.await_count == 2

    @pytest.mark.asyncio
    async def test_a_startup_recovery_that_could_not_finish_comes_back_on_its_own(
        self,
        tmp_path: Path,
    ) -> None:
        """The gates that arm this sweep are startup events, and they fire once.

        A card the sweep could not settle is still in the room and still
        clickable, with no live waiter behind it to answer a click. Nothing
        else will bring the sweep back for it, so an unfinished pass has to
        arrange the next one itself rather than mark the work done.
        """
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        sweeps = [
            _ApprovalStartupSweep(discarded=0, failed=1),
            _ApprovalStartupSweep(discarded=1, failed=0),
        ]
        with (
            patch("mindroom.approval.recovery._STARTUP_CLEANUP_INITIAL_RETRY_SECONDS", 0.0),
            _mock_approval_recovery(orchestrator, side_effect=sweeps) as recover_approval_cards_on_startup,
        ):
            orchestrator._approval_recovery.reset_startup_cleanup_gate()
            await orchestrator._approval_recovery.mark_startup_runtime_support_ready()
            await orchestrator.handle_bot_ready(bot)
            assert recover_approval_cards_on_startup.await_count == 1

            await _await_until(lambda: recover_approval_cards_on_startup.await_count == 2)

            # The second pass settled everything, so nothing schedules a third.
            await orchestrator._approval_recovery.mark_startup_runtime_support_ready()

        await orchestrator._approval_recovery.close()
        assert recover_approval_cards_on_startup.await_count == 2

    @pytest.mark.asyncio
    async def test_a_startup_recovery_that_keeps_coming_up_short_gets_louder(self, tmp_path: Path) -> None:
        """A sweep still owed something long after start says so at error level.

        It keeps asking, because a pass cannot take a row that is still being
        published and the outage that outlasts a fixed budget is exactly when
        cleanup is owed most. What changes is the volume: this far in, nothing
        transient explains it, and the quiet warning has already been ignored
        nine times.
        """
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        with (
            patch("mindroom.approval.recovery._STARTUP_CLEANUP_INITIAL_RETRY_SECONDS", 0.0),
            patch("mindroom.approval.recovery._STARTUP_CLEANUP_ATTEMPTS_BEFORE_ESCALATION", 3),
            _mock_approval_recovery(
                orchestrator,
                return_value=_ApprovalStartupSweep(discarded=0, failed=1),
            ) as recover_approval_cards_on_startup,
            capture_logs() as logs,
        ):
            orchestrator._approval_recovery.reset_startup_cleanup_gate()
            await orchestrator._approval_recovery.mark_startup_runtime_support_ready()
            await orchestrator.handle_bot_ready(bot)

            await _await_until(lambda: recover_approval_cards_on_startup.await_count >= 4)
            await orchestrator._approval_recovery.close()

        incomplete = [entry for entry in logs if entry["event"] == "tool_approval_startup_recovery_incomplete"]
        assert [entry["log_level"] for entry in incomplete[:4]] == ["warning", "warning", "error", "error"]
        assert incomplete[0]["owed_count"] == 1

        # Every pass says what it walked, including the ones that settled
        # nothing, so a quiet sweep is not mistaken for a sweep that never ran.
        finished = [entry for entry in logs if entry["event"] == "approval_startup_recovery_finished"]
        assert len(finished) == len(incomplete)
        assert finished[0]["owed_count"] == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stop_retrying",
        [
            pytest.param("cancel", id="cancelled-at-shutdown"),
            pytest.param("reset", id="cancelled-by-a-fresh-runtime-start"),
        ],
    )
    async def test_a_startup_recovery_that_keeps_failing_keeps_backing_off(
        self,
        tmp_path: Path,
        stop_retrying: str,
    ) -> None:
        """One extra attempt is not a retry policy.

        A retry runs the sweep itself, so the pass that discovers another
        attempt is owed is running inside the task that would have to be
        replaced. Refusing to arm a successor while a retry is live therefore
        refuses to arm the successor of the retry asking for one: two
        consecutive failures and the sweep gives up until the next restart,
        with the backoff never reached at all.

        The successor still has to be reachable once it is armed that way. A
        retry chain nobody can stop is a task that outlives the runtime, so
        both ways of standing it down are checked against the same chain.
        """
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        recovery = orchestrator._approval_recovery
        # The wait each attempt was scheduled with, read as the sweep runs.
        # Reading the runtime's own countdown is what tells a backoff that
        # grows apart from one that is recomputed from the same start forever.
        waits: list[float] = []

        async def _never_finishes() -> _ApprovalStartupSweep:
            waits.append(recovery._startup_cleanup_retry_delay)
            return _ApprovalStartupSweep(discarded=0, failed=1)

        with (
            patch("mindroom.approval.recovery._STARTUP_CLEANUP_INITIAL_RETRY_SECONDS", 0.001),
            _mock_approval_recovery(orchestrator, side_effect=_never_finishes) as recover_approval_cards_on_startup,
        ):
            recovery.reset_startup_cleanup_gate()
            await recovery.mark_startup_runtime_support_ready()
            await orchestrator.handle_bot_ready(bot)

            # The first pass came from the startup gates; everything after it
            # was arranged by the failure before it, with no gate involved.
            await _await_until(lambda: recover_approval_cards_on_startup.await_count >= 4)

            waiting = _retry_tasks()
            assert len(waiting) == 1
            if stop_retrying == "cancel":
                await recovery.close()
            else:
                recovery.reset_startup_cleanup_gate()
            await _await_until(waiting[0].done)
            # Cancelled rather than left to expire, and nothing armed behind
            # it: a chain that re-arms itself must still be stoppable at one
            # point, or shutdown leaves a task running.
            assert waiting[0].cancelled()
            assert not _retry_tasks()

        # Each attempt waited longer than the one before it, which is only
        # true if every attempt was armed by its predecessor rather than the
        # same first failure being answered once.
        assert waits[:4] == sorted(waits[:4])
        assert waits[0] < waits[3]

    @pytest.mark.asyncio
    async def test_shutdown_stands_down_a_retry_caught_part_way_through_a_sweep(
        self,
        tmp_path: Path,
    ) -> None:
        """The retry holds the cleanup lock while it sweeps, and shutdown still has to win.

        Cancelling a sleeping retry is the easy half. A retry that has woken up
        is inside the sweep, holding the lock, with the cancellation having to
        travel through the store call it is waiting on -- and the sweep's own
        error handling is broad. If anything swallowed it the task would
        outlive the runtime that is tearing down around it.
        """
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        recovery = orchestrator._approval_recovery
        sweeps_started = 0
        retry_is_sweeping = asyncio.Event()
        never_finishes = asyncio.Event()

        async def _sweep() -> _ApprovalStartupSweep:
            nonlocal sweeps_started
            sweeps_started += 1
            # The first sweep is the startup gate's; the second is the retry's,
            # and it is held open so the cancellation lands inside it.
            if sweeps_started >= 2:
                retry_is_sweeping.set()
                await never_finishes.wait()
            return _ApprovalStartupSweep(discarded=0, failed=1)

        with (
            patch("mindroom.approval.recovery._STARTUP_CLEANUP_INITIAL_RETRY_SECONDS", 0.001),
            _mock_approval_recovery(orchestrator, side_effect=_sweep),
        ):
            recovery.reset_startup_cleanup_gate()
            await recovery.mark_startup_runtime_support_ready()
            await orchestrator.handle_bot_ready(bot)

            # Wait until the retry has woken and is inside the sweep, not
            # merely scheduled to run one later.
            waiting = _retry_tasks()
            assert len(waiting) == 1
            await _await_until(retry_is_sweeping.is_set)
            assert sweeps_started == 2

            await recovery.close()

        assert waiting[0].cancelled()
        assert not _retry_tasks()

    @pytest.mark.asyncio
    async def test_a_finished_sweep_stands_down_the_retry_it_no_longer_needs(
        self,
        tmp_path: Path,
    ) -> None:
        """A retry made pointless is not thereby made harmless.

        A startup gate can fire again while an earlier failure's retry is still
        waiting, and that pass can be the one that finishes the work. The
        waiting task is then sleeping for up to half a minute with nothing left
        to do. Merely dropping the handle to it leaves a task no shutdown can
        reach, so the sweep that made it unnecessary has to stand it down.
        """
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())
        orchestrator.config.tool_approval.timeout_days = 7.0
        orchestrator.config.tool_approval.rules = []

        bot = MagicMock()
        bot.agent_name = "router"
        bot.running = True
        bot.client = make_matrix_client_mock(user_id="@mindroom_router:localhost")
        install_bots(orchestrator, {"router": bot})

        recovery = orchestrator._approval_recovery
        sweeps = [
            _ApprovalStartupSweep(discarded=0, failed=1),
            _ApprovalStartupSweep(discarded=1, failed=0),
        ]
        # The default delay, deliberately: the retry has to still be waiting
        # when the second gate arrives, or it is not the case under test.
        with _mock_approval_recovery(orchestrator, side_effect=sweeps) as recover_approval_cards_on_startup:
            recovery.reset_startup_cleanup_gate()
            await recovery.mark_startup_runtime_support_ready()
            await orchestrator.handle_bot_ready(bot)
            waiting = _retry_tasks()
            assert len(waiting) == 1

            await recovery.mark_startup_runtime_support_ready()
            await _await_until(waiting[0].done)
            # Cancelled, not merely finished. A task left to wake on its own
            # ends the same way from the outside and is exactly the orphan
            # this stands against, so the distinction is the whole assertion.
            assert waiting[0].cancelled()

        assert recover_approval_cards_on_startup.await_count == 2

    @pytest.mark.asyncio
    async def test_orchestrator_waits_for_homeserver_before_initialize(self, tmp_path: Path) -> None:
        """Matrix readiness must gate initialize(), which creates the internal Matrix user."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=_mock_cfg(source_fingerprint=None),
        )
        call_order: list[str] = []

        async def _wait_for_homeserver(*_args: object, **_kwargs: object) -> None:
            call_order.append("wait_for_homeserver")

        async def _initialize(*, sync_mcp: bool = True) -> None:
            assert not sync_mcp
            call_order.append("initialize")
            bot = MagicMock()
            bot.agent_name = "router"
            bot.start = AsyncMock()
            bot.recover_pending_turn_journal_events = AsyncMock()
            _bind_orderly_shutdown(bot)
            install_bots(orchestrator, {"router": bot})

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=_wait_for_homeserver),
            patch.object(orchestrator, "initialize", side_effect=_initialize),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            await _run_orchestrator_start_until_ready(orchestrator)

        assert call_order[:2] == ["wait_for_homeserver", "initialize"]

    @pytest.mark.asyncio
    async def test_wait_for_matrix_homeserver_returns_when_versions(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The homeserver wait should return as soon as `/versions` succeeds."""
        calls = 0

        class _FakeAsyncClient:
            def __init__(self, *args: object, **kwargs: object) -> None:
                del args, kwargs

            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
                del exc_type, exc, tb

            async def get(self, url: str) -> httpx.Response:
                nonlocal calls
                calls += 1
                request = httpx.Request("GET", url)
                return httpx.Response(200, json={"versions": ["v1.1"]}, request=request)

        monkeypatch.setattr("mindroom.orchestration.runtime.httpx.AsyncClient", _FakeAsyncClient)
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )

        await wait_for_matrix_homeserver(
            runtime_paths=runtime_paths,
            timeout_seconds=0.1,
            retry_interval_seconds=0,
        )

        assert calls == 1

    def test_matrix_homeserver_startup_timeout_defaults_to_infinite(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Unset or zero startup timeouts should wait forever."""
        monkeypatch.delenv("MINDROOM_MATRIX_HOMESERVER_STARTUP_TIMEOUT_SECONDS", raising=False)
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )
        assert _matrix_homeserver_startup_timeout_seconds_from_env(runtime_paths) is None

        monkeypatch.setenv("MINDROOM_MATRIX_HOMESERVER_STARTUP_TIMEOUT_SECONDS", "0")
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )
        assert _matrix_homeserver_startup_timeout_seconds_from_env(runtime_paths) is None

    def test_matrix_homeserver_startup_timeout_reads_positive_seconds(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A positive timeout env var should bound the startup wait."""
        monkeypatch.setenv("MINDROOM_MATRIX_HOMESERVER_STARTUP_TIMEOUT_SECONDS", "45")
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )
        assert _matrix_homeserver_startup_timeout_seconds_from_env(runtime_paths) == 45

    def test_matrix_homeserver_startup_timeout_rejects_negative_values(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Negative timeout values are invalid."""
        monkeypatch.setenv("MINDROOM_MATRIX_HOMESERVER_STARTUP_TIMEOUT_SECONDS", "-1")
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )
        with pytest.raises(ValueError, match="must be 0 or a positive integer"):
            _matrix_homeserver_startup_timeout_seconds_from_env(runtime_paths)

    @pytest.mark.asyncio
    async def test_wait_for_matrix_homeserver_retries_on_connection_errors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Transient transport failures should be retried until `/versions` succeeds."""
        responses: list[Exception | httpx.Response] = [
            httpx.ConnectError("boom"),
            httpx.ConnectError("boom again"),
            httpx.Response(
                200,
                json={"versions": ["v1.1"]},
                request=httpx.Request("GET", "http://localhost/_matrix/client/versions"),
            ),
        ]

        class _FakeAsyncClient:
            def __init__(self, *args: object, **kwargs: object) -> None:
                del args, kwargs

            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
                del exc_type, exc, tb

            async def get(self, _url: str) -> httpx.Response:
                response = responses.pop(0)
                if isinstance(response, Exception):
                    raise response
                return response

        monkeypatch.setattr("mindroom.orchestration.runtime.httpx.AsyncClient", _FakeAsyncClient)
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )

        await wait_for_matrix_homeserver(
            runtime_paths=runtime_paths,
            timeout_seconds=0.1,
            retry_interval_seconds=0,
        )

        assert responses == []

    @pytest.mark.asyncio
    async def test_wait_for_matrix_homeserver_fails_fast_on_certificate_verification_error(
        self,
        tmp_path: Path,
    ) -> None:
        """A real TLS handshake with an untrusted certificate stops startup instead of waiting for the timeout."""
        async with _self_signed_matrix_server(tmp_path) as (homeserver, _certificate_path):
            runtime_paths = resolve_runtime_paths(
                config_path=tmp_path / "config.yaml",
                storage_path=tmp_path,
                process_env={"MATRIX_HOMESERVER": homeserver},
            )
            with pytest.raises(PermanentStartupError) as raised:
                await wait_for_matrix_homeserver(
                    runtime_paths=runtime_paths,
                    timeout_seconds=10.0,
                    retry_interval_seconds=10.0,
                )

        message = str(raised.value)
        assert homeserver in message
        assert "certificate verify failed" in message
        assert "SSL_CERT_FILE" in message

    @pytest.mark.asyncio
    @pytest.mark.parametrize("trust", ["ssl_verify_disabled", "matrix_login_trust"])
    async def test_wait_for_matrix_homeserver_accepts_certificates_matrix_logins_accept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        trust: str,
    ) -> None:
        """The probe trusts exactly what Matrix logins trust, so fail-fast never rejects a usable homeserver."""
        async with _self_signed_matrix_server(tmp_path) as (homeserver, certificate_path):
            process_env = {"MATRIX_HOMESERVER": homeserver}
            if trust == "ssl_verify_disabled":
                process_env["MATRIX_SSL_VERIFY"] = "false"
            else:
                # Only the Matrix login trust accepts the certificate; httpx's default trust does not.
                monkeypatch.setattr(
                    client_session,
                    "verifying_ssl_context",
                    lambda _env, **_: ssl.create_default_context(cafile=certificate_path),
                )
            runtime_paths = resolve_runtime_paths(
                config_path=tmp_path / "config.yaml",
                storage_path=tmp_path,
                process_env=process_env,
            )
            await wait_for_matrix_homeserver(
                runtime_paths=runtime_paths,
                timeout_seconds=10.0,
                retry_interval_seconds=10.0,
            )

    @pytest.mark.asyncio
    async def test_wait_for_matrix_homeserver_times_out_when_never_ready(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The homeserver wait should fail fast when `/versions` never becomes valid."""

        class _FakeAsyncClient:
            def __init__(self, *args: object, **kwargs: object) -> None:
                del args, kwargs

            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
                del exc_type, exc, tb

            async def get(self, url: str) -> httpx.Response:
                request = httpx.Request("GET", url)
                return httpx.Response(503, text="starting", request=request)

        monkeypatch.setattr("mindroom.orchestration.runtime.httpx.AsyncClient", _FakeAsyncClient)
        runtime_paths = resolve_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path,
            process_env=dict(os.environ),
        )

        with pytest.raises(TimeoutError, match="Timed out waiting for Matrix homeserver"):
            await wait_for_matrix_homeserver(
                runtime_paths=runtime_paths,
                timeout_seconds=0.01,
                retry_interval_seconds=0.001,
            )

    @pytest.mark.asyncio
    async def test_orchestrator_start_schedules_retry_for_failed_agents(self, tmp_path: Path) -> None:
        """Startup should keep degraded agents around and retry them in the background."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=_mock_cfg(source_fingerprint=None),
        )

        router_bot = MagicMock()
        router_bot.agent_name = "router"
        router_bot.start = AsyncMock()
        router_bot.recover_pending_turn_journal_events = AsyncMock()
        _bind_orderly_shutdown(router_bot)

        failing_bot = MagicMock()
        failing_bot.agent_name = "general"
        failing_bot.start = AsyncMock(side_effect=RuntimeError("start failed"))
        _bind_orderly_shutdown(failing_bot)

        install_bots(orchestrator, {"router": router_bot, "general": failing_bot})

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator.fleet, "schedule_retries") as mock_schedule_retry,
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            await _run_orchestrator_start_until_ready(orchestrator)

        assert "general" in orchestrator.agent_bots
        mock_schedule_retry.assert_called_once_with(["general"])

    @pytest.mark.asyncio
    async def test_full_startup_does_not_recover_router_before_first_sync(
        self,
        tmp_path: Path,
    ) -> None:
        """Initial startup must wait for router and responder generation first syncs."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=_mock_cfg(source_fingerprint=None),
        )
        orchestrator.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=True)
        responder_started = False
        runtime_support_bound = False
        runtimes_before_sync: list[ToolJobRuntime | None] = []
        start_sync = orchestrator.fleet.start_sync

        def record_runtime_before_sync(bots: list[AgentBot]) -> None:
            runtimes_before_sync.append(get_background_runtime(orchestrator.runtime_paths))
            start_sync(bots)

        router_bot = MagicMock()
        router_bot.agent_name = ROUTER_AGENT_NAME
        router_bot.running = True
        router_bot.first_sync_complete = False
        router_bot.start = AsyncMock()
        _bind_orderly_shutdown(router_bot)

        async def recover_router_turns() -> None:
            assert responder_started
            assert runtime_support_bound

        router_bot.recover_pending_turn_journal_events = AsyncMock(side_effect=recover_router_turns)

        responder_bot = MagicMock()
        responder_bot.agent_name = "general"
        responder_bot.running = False
        responder_bot.first_sync_complete = False

        async def start_responder() -> bool:
            nonlocal responder_started
            responder_started = True
            responder_bot.running = True
            return True

        responder_bot.start = AsyncMock(side_effect=start_responder)
        _bind_orderly_shutdown(responder_bot)
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot, "general": responder_bot})

        def bind_runtime_support() -> None:
            nonlocal runtime_support_bound
            runtime_support_bound = True

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
            # Without room-backed access, startup publication does not wait for first syncs.
            patch.object(orchestrator.agent_reply_memberships, "needs_refresh", return_value=False),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator, "_bind_started_runtime_support_services", side_effect=bind_runtime_support),
            patch.object(orchestrator.fleet, "start_sync", side_effect=record_runtime_before_sync),
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            await _run_orchestrator_start_until_ready(orchestrator)

        router_bot.recover_pending_turn_journal_events.assert_not_awaited()
        assert runtimes_before_sync
        assert all(runtime is not None for runtime in runtimes_before_sync)

    @pytest.mark.asyncio
    async def test_router_turn_recovery_delegates_unready_responder_filtering(
        self,
        tmp_path: Path,
    ) -> None:
        """Router replay must filter unready dependencies per durable obligation."""
        config = _runtime_bound_config(
            Config(
                server_emoji={"enabled": True},
                agents={
                    "general": AgentConfig(
                        display_name="General",
                        role="General assistant",
                    ),
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        orchestrator._runtime_ready_event.set()

        router_bot = MagicMock()
        router_bot.agent_name = ROUTER_AGENT_NAME
        router_bot.running = True
        router_bot.first_sync_complete = True
        router_bot.recover_pending_turn_journal_events = AsyncMock()

        responder_bot = MagicMock()
        responder_bot.agent_name = "general"
        responder_bot.running = True
        responder_bot.first_sync_complete = False
        responder_bot.recover_pending_turn_journal_events = AsyncMock()

        install_bots(
            orchestrator,
            {
                ROUTER_AGENT_NAME: router_bot,
                "general": responder_bot,
            },
        )

        await orchestrator.turn_recovery.recover()
        router_bot.recover_pending_turn_journal_events.assert_awaited_once_with()

        responder_bot.first_sync_complete = True
        await orchestrator.handle_bot_ready(responder_bot)
        assert await wait_for_background_tasks(
            timeout=SETTLE_TIMEOUT_SECONDS,
            owner=orchestrator.turn_recovery.task_owner,
        )

        assert router_bot.recover_pending_turn_journal_events.await_count == 2
        responder_bot.recover_pending_turn_journal_events.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_scheduled_turn_recovery_isolates_and_retries_one_bot_failure(
        self,
        tmp_path: Path,
    ) -> None:
        """One transient store failure must not strand this or any later ready bot."""
        config = _runtime_bound_config(
            Config(
                server_emoji={"enabled": True},
                agents={"general": AgentConfig(display_name="General", role="General assistant")},
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        orchestrator._runtime_ready_event.set()

        router_bot = MagicMock()
        router_bot.running = True
        router_bot.first_sync_complete = True
        router_bot.recover_pending_turn_journal_events = AsyncMock(
            side_effect=[OSError("store unavailable"), None],
        )
        responder_bot = MagicMock()
        responder_bot.running = True
        responder_bot.first_sync_complete = True
        responder_bot.recover_pending_turn_journal_events = AsyncMock()
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot, "general": responder_bot})

        with patch("mindroom.orchestration.runtime.retry_delay_seconds", return_value=0) as retry_delay:
            orchestrator.turn_recovery.schedule()
            assert await wait_for_background_tasks(
                timeout=SETTLE_TIMEOUT_SECONDS,
                owner=orchestrator.turn_recovery.task_owner,
            )

        assert router_bot.recover_pending_turn_journal_events.await_count == 2
        assert responder_bot.recover_pending_turn_journal_events.await_count == 2
        retry_delay.assert_called_once_with(
            1,
            initial_delay_seconds=STARTUP_RETRY_INITIAL_DELAY_SECONDS,
            max_delay_seconds=STARTUP_RETRY_MAX_DELAY_SECONDS,
        )
        assert not orchestrator.turn_recovery._requested
        assert orchestrator.turn_recovery._task is None

    @pytest.mark.asyncio
    async def test_regular_agent_turn_recovery_waits_for_own_first_sync(
        self,
        tmp_path: Path,
    ) -> None:
        """A regular agent must recover turns only after its room state is current."""
        config = _runtime_bound_config(
            Config(
                agents={
                    "general": AgentConfig(
                        display_name="General",
                        role="General assistant",
                    ),
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        bot = MagicMock()
        bot.running = True
        bot.first_sync_complete = False
        bot.recover_pending_turn_journal_events = AsyncMock()
        install_bots(orchestrator, {"general": bot})

        await orchestrator.turn_recovery.recover()
        bot.recover_pending_turn_journal_events.assert_not_awaited()

        bot.first_sync_complete = True
        await orchestrator.turn_recovery.recover()

        bot.recover_pending_turn_journal_events.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_router_turn_recovery_ignores_running_unready_unrelated_agent(
        self,
        tmp_path: Path,
    ) -> None:
        """A running stuck responder must not park unrelated durable router work."""
        config = _runtime_bound_config(
            Config(
                server_emoji={"enabled": True},
                agents={
                    "healthy": AgentConfig(display_name="Healthy", role="Available responder"),
                    "failed": AgentConfig(display_name="Failed", role="Unavailable responder"),
                },
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)

        router_bot = MagicMock()
        router_bot.running = True
        router_bot.first_sync_complete = True
        router_bot.recover_pending_turn_journal_events = AsyncMock()

        healthy_bot = MagicMock()
        healthy_bot.running = True
        healthy_bot.first_sync_complete = True
        healthy_bot.recover_pending_turn_journal_events = AsyncMock()

        stuck_bot = MagicMock()
        stuck_bot.running = True
        stuck_bot.first_sync_complete = False
        stuck_bot.recover_pending_turn_journal_events = AsyncMock()

        install_bots(
            orchestrator,
            {
                ROUTER_AGENT_NAME: router_bot,
                "healthy": healthy_bot,
                "failed": stuck_bot,
            },
        )

        await orchestrator.turn_recovery.recover()

        router_bot.recover_pending_turn_journal_events.assert_awaited_once_with()
        healthy_bot.recover_pending_turn_journal_events.assert_awaited_once_with()
        stuck_bot.recover_pending_turn_journal_events.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bot_ready_schedules_blocked_turn_recovery_without_blocking_sync(
        self,
        tmp_path: Path,
    ) -> None:
        """Ready callbacks must not await full recovered turns on the sync task."""
        config = _runtime_bound_config(Config(server_emoji={"enabled": True}), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        orchestrator._runtime_ready_event.set()
        recovery_started = asyncio.Event()
        release_recovery = asyncio.Event()

        async def recover_turns() -> None:
            recovery_started.set()
            await release_recovery.wait()

        router_bot = MagicMock()
        router_bot.running = True
        router_bot.first_sync_complete = True
        router_bot.recover_pending_turn_journal_events = AsyncMock(side_effect=recover_turns)
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot})

        ready_task = asyncio.create_task(orchestrator.handle_bot_ready(router_bot))
        try:
            await recovery_started.wait()
            assert ready_task.done()
            recovery_task = orchestrator.turn_recovery._task
            assert recovery_task is not None
            assert not recovery_task.done()
        finally:
            release_recovery.set()
            await ready_task

        assert await wait_for_background_tasks(
            timeout=SETTLE_TIMEOUT_SECONDS,
            owner=orchestrator.turn_recovery.task_owner,
        )
        assert recovery_task.done()

    @pytest.mark.asyncio
    async def test_a_bot_ready_during_a_blocked_recovery_pass_releases_its_replay_at_once(
        self,
        tmp_path: Path,
    ) -> None:
        """A newly ready bot's replay is not held behind another bot's drain; its own drain follows that pass."""
        config = _runtime_bound_config(
            Config(
                server_emoji={"enabled": True},
                agents={"general": AgentConfig(display_name="General", role="General assistant")},
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        orchestrator._runtime_ready_event.set()
        router_draining = asyncio.Event()
        release_router = asyncio.Event()

        async def drain_router() -> None:
            router_draining.set()
            await release_router.wait()

        router_bot = MagicMock()
        router_bot.running = True
        router_bot.first_sync_complete = True
        router_bot.recover_pending_turn_journal_events = AsyncMock(side_effect=drain_router)
        general_bot = MagicMock()
        general_bot.running = True
        general_bot.first_sync_complete = False
        general_bot.recover_pending_turn_journal_events = AsyncMock()
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot, "general": general_bot})

        orchestrator.turn_recovery.schedule()
        await router_draining.wait()
        general_bot.release_pending_turn_journal_replay.assert_not_called()

        general_bot.first_sync_complete = True
        await orchestrator.handle_bot_ready(general_bot)

        general_bot.release_pending_turn_journal_replay.assert_called()
        general_bot.recover_pending_turn_journal_events.assert_not_awaited()
        release_router.set()
        assert await wait_for_background_tasks(
            timeout=SETTLE_TIMEOUT_SECONDS,
            owner=orchestrator.turn_recovery.task_owner,
        )
        general_bot.recover_pending_turn_journal_events.assert_awaited()

    @pytest.mark.asyncio
    async def test_a_recovery_pass_drains_the_generation_that_replaced_a_bot_during_an_earlier_drain(
        self,
        tmp_path: Path,
    ) -> None:
        """A drain resolves its entity's current generation after the previous drain's awaits."""
        config = _runtime_bound_config(
            Config(
                server_emoji={"enabled": True},
                agents={"general": AgentConfig(display_name="General", role="General assistant")},
            ),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        replacement = MagicMock()
        replacement.running = True
        replacement.first_sync_complete = True
        replacement.recover_pending_turn_journal_events = AsyncMock()

        async def drain_router_while_general_is_replaced() -> None:
            swap_fleet_bot(orchestrator, "general", replacement)

        router_bot = MagicMock()
        router_bot.running = True
        router_bot.first_sync_complete = True
        router_bot.recover_pending_turn_journal_events = AsyncMock(side_effect=drain_router_while_general_is_replaced)
        retired = MagicMock()
        retired.running = True
        retired.first_sync_complete = True
        retired.recover_pending_turn_journal_events = AsyncMock()
        install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot, "general": retired})

        await orchestrator.turn_recovery.recover()

        retired.recover_pending_turn_journal_events.assert_not_awaited()
        replacement.recover_pending_turn_journal_events.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_full_startup_does_not_recover_team_before_member_first_sync(
        self,
        tmp_path: Path,
    ) -> None:
        """Team turn replay must wait until a concurrently starting member is available."""
        config = _configured_team_test_config(tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        team_started = asyncio.Event()
        member_starting = asyncio.Event()
        release_member = asyncio.Event()

        router_bot = MagicMock()
        router_bot.agent_name = ROUTER_AGENT_NAME
        router_bot.running = True
        router_bot.start = AsyncMock()
        router_bot.recover_pending_turn_journal_events = AsyncMock()
        _bind_orderly_shutdown(router_bot)

        team_bot = MagicMock()
        team_bot.agent_name = "support_team"
        team_bot.running = False
        team_bot.first_sync_complete = False

        async def start_team() -> bool:
            team_bot.running = True
            team_started.set()
            return True

        async def recover_team_turns() -> None:
            assert team_bot.running
            assert member_bot.running

        team_bot.start = AsyncMock(side_effect=start_team)
        team_bot.recover_pending_turn_journal_events = AsyncMock(side_effect=recover_team_turns)
        _bind_orderly_shutdown(team_bot)

        member_bot = MagicMock()
        member_bot.agent_name = "general"
        member_bot.running = False
        member_bot.first_sync_complete = False
        member_bot.recover_pending_turn_journal_events = AsyncMock()

        async def start_member() -> bool:
            member_starting.set()
            await release_member.wait()
            member_bot.running = True
            return True

        member_bot.start = AsyncMock(side_effect=start_member)
        _bind_orderly_shutdown(member_bot)
        install_bots(
            orchestrator,
            {
                ROUTER_AGENT_NAME: router_bot,
                "support_team": team_bot,
                "general": member_bot,
            },
        )

        await orchestrator.turn_recovery.recover()
        team_bot.recover_pending_turn_journal_events.assert_not_awaited()

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
            # Without room-backed access, startup publication does not wait for first syncs.
            patch.object(orchestrator.agent_reply_memberships, "needs_refresh", return_value=False),
            patch.object(orchestrator._rooms, "resolve_aliases"),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator, "_bind_started_runtime_support_services"),
            patch("mindroom.orchestrator.check_embedder_health", new=AsyncMock()),
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            startup_task = asyncio.create_task(_run_orchestrator_start_until_ready(orchestrator))
            try:
                await asyncio.wait_for(asyncio.gather(team_started.wait(), member_starting.wait()), timeout=1.0)
                team_bot.recover_pending_turn_journal_events.assert_not_awaited()
            finally:
                release_member.set()
            await startup_task

        team_bot.recover_pending_turn_journal_events.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_background_member_retry_releases_team_recovery_after_first_sync(
        self,
        tmp_path: Path,
    ) -> None:
        """A background start must wait for the new member generation's first sync."""
        config = _configured_team_test_config(tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        orchestrator._runtime_ready_event.set()

        router_bot = MagicMock()
        router_bot.agent_name = ROUTER_AGENT_NAME
        router_bot.running = True
        router_bot.recover_pending_turn_journal_events = AsyncMock()

        team_bot = MagicMock()
        team_bot.agent_name = "support_team"
        team_bot.running = True
        team_bot.first_sync_complete = True
        team_bot.recover_pending_turn_journal_events = AsyncMock()

        member_bot = MagicMock()
        member_bot.agent_name = "general"
        member_bot.running = False
        member_bot.first_sync_complete = False
        member_bot.recover_pending_turn_journal_events = AsyncMock()

        async def start_member() -> bool:
            member_bot.running = True
            return True

        member_bot.start = AsyncMock(side_effect=start_member)
        install_bots(
            orchestrator,
            {
                ROUTER_AGENT_NAME: router_bot,
                "support_team": team_bot,
                "general": member_bot,
            },
        )

        with (
            patch.object(orchestrator, "_entities_blocked_by_failed_mcp_servers", return_value=set()),
            patch.object(orchestrator, "_bind_started_runtime_support_services"),
            patch.object(orchestrator._rooms, "resolve_aliases"),
            patch.object(orchestrator.fleet, "start_sync"),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
        ):
            await _run_start_retry(orchestrator, "general")

        team_bot.recover_pending_turn_journal_events.assert_not_awaited()
        member_bot.first_sync_complete = True
        await orchestrator.handle_bot_ready(member_bot)
        assert await wait_for_background_tasks(
            timeout=SETTLE_TIMEOUT_SECONDS,
            owner=orchestrator.turn_recovery.task_owner,
        )

        team_bot.recover_pending_turn_journal_events.assert_awaited_once_with()
        member_bot.recover_pending_turn_journal_events.assert_awaited_once_with()

    @pytest.mark.asyncio
    async def test_background_bot_start_does_not_wait_for_dispatch_recovery(
        self,
        tmp_path: Path,
    ) -> None:
        """Dispatch maintenance must not leave a successfully started bot unsynced."""
        config = _runtime_bound_config(
            Config(agents={"general": AgentConfig(display_name="General", role="General assistant")}),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        bot = MagicMock()
        bot.running = True
        bot.start = AsyncMock()
        bot.recover_pending_turn_journal_events = AsyncMock(side_effect=OSError("store unavailable"))
        install_bots(orchestrator, {"general": bot})
        order: list[str] = []

        with (
            patch.object(orchestrator, "_entities_blocked_by_failed_mcp_servers", return_value=set()),
            patch.object(orchestrator, "_bind_started_runtime_support_services"),
            patch.object(orchestrator._rooms, "resolve_aliases"),
            patch.object(
                orchestrator.turn_recovery,
                "schedule",
                side_effect=lambda: order.append("recovery_scheduled"),
            ),
            patch.object(orchestrator.fleet, "start_sync", side_effect=lambda *_args: order.append("sync_started")),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator._external_trigger_runtime, "bind_if_ready"),
        ):
            await _run_start_retry(orchestrator, "general")

        assert order == ["sync_started", "recovery_scheduled"]
        bot.recover_pending_turn_journal_events.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_orchestrator_start_skips_retry_for_permanent_failures(self, tmp_path: Path) -> None:
        """Permanent startup failures should leave bots disabled without retry loops."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=_mock_cfg(source_fingerprint=None),
        )

        router_bot = MagicMock()
        router_bot.agent_name = "router"
        router_bot.start = AsyncMock()
        router_bot.recover_pending_turn_journal_events = AsyncMock()
        _bind_orderly_shutdown(router_bot)

        failing_bot = MagicMock()
        failing_bot.agent_name = "general"
        failing_bot.start = AsyncMock(side_effect=PermanentMatrixStartupError("boom"))
        _bind_orderly_shutdown(failing_bot)

        install_bots(orchestrator, {"router": router_bot, "general": failing_bot})

        with (
            patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
            patch.object(orchestrator._rooms, "setup", new=AsyncMock()),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator.fleet, "schedule_retries") as mock_schedule_retry,
            patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
        ):
            await _run_orchestrator_start_until_ready(orchestrator)

        assert "general" in orchestrator.agent_bots
        mock_schedule_retry.assert_called_once_with([])

    @pytest.mark.asyncio
    async def test_background_bot_recovery_stops_on_permanent_room_setup_failure(self, tmp_path: Path) -> None:
        """Recovered background starts should not retry permanent room setup failures forever."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=_mock_cfg())

        bot = MagicMock()
        bot.agent_name = "general"
        bot.start = AsyncMock()
        install_bots(orchestrator, {"general": bot})

        with (
            patch.object(orchestrator, "_entities_blocked_by_failed_mcp_servers", return_value=set()),
            patch.object(
                orchestrator._rooms,
                "setup",
                new=AsyncMock(side_effect=PermanentStartupError("bad ADC")),
            ),
            pytest.raises(PermanentStartupError, match="bad ADC"),
        ):
            await _run_start_retry(orchestrator, "general")

    @pytest.mark.asyncio
    async def test_orchestrator_stop_shuts_down_approvals_before_mcp_manager(
        self,
        tmp_path: Path,
    ) -> None:
        """Approval tasks stop before later subsystem shutdown can fail."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
        calls: list[str] = []

        async def _shutdown_approvals() -> None:
            calls.append("approvals")

        async def _stop_mcp_manager() -> None:
            calls.append("mcp")
            msg = "mcp shutdown failed"
            raise RuntimeError(msg)

        async def _shutdown_scripts() -> None:
            calls.append("scripts")
            msg = "script shutdown failed"
            raise RuntimeError(msg)

        orchestrator._knowledge_refresh_scheduler = MagicMock()
        orchestrator._knowledge_refresh_scheduler.shutdown = AsyncMock()

        with (
            patch.object(
                type(orchestrator._script_runtime),
                "shutdown",
                new=AsyncMock(side_effect=_shutdown_scripts),
            ),
            patch(
                "mindroom.orchestrator.shutdown_approval_runtime",
                new=AsyncMock(side_effect=_shutdown_approvals),
            ) as mock_shutdown_approvals,
            patch.object(orchestrator.config_reload, "cancel", new=AsyncMock()),
            patch.object(orchestrator._memory_auto_flush, "stop", new=AsyncMock()),
            patch.object(orchestrator._knowledge_source_watcher, "stop", new=AsyncMock()),
            patch.object(orchestrator.fleet, "cancel_retries", new=AsyncMock()),
            patch.object(orchestrator, "_stop_mcp_manager", new=AsyncMock(side_effect=_stop_mcp_manager)),
            pytest.raises(RuntimeError, match="mcp shutdown failed"),
        ):
            await orchestrator.stop()

        with pytest.raises(CliAuthenticationError, match="closed"):
            orchestrator.agent_cli_registry.register(MagicMock(spec=CliOperationOwner))
        assert calls == ["scripts", "approvals", "mcp"]
        mock_shutdown_approvals.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_orchestrator_stop_invalidates_hook_registries_first(
        self,
        tmp_path: Path,
    ) -> None:
        """Shutdown must retire orchestrator hooks before stopping subsystems."""
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=Config(),
        )
        active_registry = HookRegistry.empty()
        orchestrator.hook_registry_state.registry = active_registry
        context = ConfigReloadedContext(
            event_name="config:reloaded",
            plugin_name="test",
            settings={},
            config=MagicMock(spec=Config),
            runtime_paths=orchestrator.runtime_paths,
            logger=MagicMock(),
            correlation_id="reload",
            _hook_registry_state=orchestrator._hook_lifetime,
            _hook_registry_snapshot=active_registry,
            changed_entities=(),
            added_entities=(),
            removed_entities=(),
            plugin_changes=(),
        )

        async def record_first_shutdown_step() -> None:
            assert orchestrator.reactive_triggers._process_shutting_down
            assert orchestrator.reactive_triggers._script_checks_stopped

        active_during_script_shutdown: list[bool] = []
        scheduling_registries: list[HookRegistry] = []

        async def record_hook_state() -> None:
            active_during_script_shutdown.append(context.is_active())
            scheduling_registries.append(orchestrator.scheduled_tasks.hooks.registry)

        assert context.is_active()
        assert orchestrator.scheduled_tasks.hooks.registry is active_registry
        with (
            patch.object(orchestrator._startup_maintenance, "cancel", side_effect=record_first_shutdown_step) as cancel,
            patch.object(
                type(orchestrator._script_runtime),
                "shutdown",
                new=AsyncMock(side_effect=record_hook_state),
            ),
            patch(
                "mindroom.orchestrator.shutdown_approval_runtime",
                new=AsyncMock(side_effect=RuntimeError("stop boundary")),
            ),
            pytest.raises(RuntimeError, match="stop boundary"),
        ):
            await orchestrator.stop()

        cancel.assert_awaited_once()
        assert active_during_script_shutdown == [False]
        # Schedule hooks no longer see the active registry once shutdown begins.
        assert [registry is active_registry for registry in scheduling_registries] == [False]

    @pytest.mark.asyncio
    async def test_config_update_forwards_plan_to_stable_script_runtime_before_replacement(
        self,
        tmp_path: Path,
    ) -> None:
        """Reload policy reaches the process-local runtime before any bot is replaced."""
        current_config = _runtime_bound_config(Config(), tmp_path)
        new_config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(current_config), config=current_config)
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
        runtime = orchestrator.script_runtime
        apply_update_plan = AsyncMock(side_effect=RuntimeError("script reload boundary"))

        with (
            patch.object(type(runtime), "apply_update_plan", new=apply_update_plan),
            pytest.raises(RuntimeError, match="script reload boundary"),
        ):
            await orchestrator._apply_config_update_plan(current_config, plan)

        apply_update_plan.assert_awaited_once_with(plan)
        assert orchestrator.script_runtime is runtime
        assert orchestrator.config is current_config

    @pytest.mark.asyncio
    async def test_plugin_reload_interrupts_scripts_before_replacing_plugin_code(
        self,
        tmp_path: Path,
    ) -> None:
        """Plugin changes cross the script interruption boundary before code is swapped."""
        current_config = _runtime_bound_config(Config(), tmp_path)
        new_config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(current_config), config=current_config)
        plan = ConfigUpdatePlan(new_config=new_config, plugin_changes=("plugins/example.py",))
        apply_update_plan = AsyncMock(side_effect=RuntimeError("script plugin boundary"))
        prepare_plugins = MagicMock()

        with (
            patch.object(type(orchestrator.script_runtime), "apply_update_plan", new=apply_update_plan),
            patch.object(orchestrator, "_stage_plugins", new=prepare_plugins),
            pytest.raises(RuntimeError, match="script plugin boundary"),
        ):
            await orchestrator._apply_config_update_plan(current_config, plan)

        apply_update_plan.assert_awaited_once_with(plan)
        prepare_plugins.assert_not_called()

    @pytest.mark.asyncio
    async def test_config_update_reopens_worker_admission_when_apply_boundary_fails(
        self,
        tmp_path: Path,
    ) -> None:
        """A failed prepare keeps the old backend authoritative and reopens admission."""
        script_agent = {"watcher": {"display_name": "Watcher", "tools": ["script"]}}
        current_config = _runtime_bound_config(Config(agents=script_agent), tmp_path)
        new_config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(current_config), config=current_config)
        plan = ConfigUpdatePlan(
            new_config=new_config,
            restart=set(),
            start=set(),
            # Removing a script agent revokes its runs, so the reload crosses the script runtime's boundary.
            remove={"watcher"},
            mindroom_user_changed=False,
            room_access_changed=False,
            matrix_space_changed=False,
            authorization_changed=False,
        )
        runtime = orchestrator.script_runtime
        old_backend = MagicMock()

        class _Lease:
            manager = old_backend
            generation_id = "old"

            def release(self) -> None:
                msg = "failed prepare must not release the old lease"
                raise AssertionError(msg)

        lease = _Lease()
        runtime._current_worker_lease = lease
        runtime.manager.worker_backend = old_backend

        with (
            patch.object(
                type(runtime),
                "_apply_update_pass",
                new=AsyncMock(side_effect=RuntimeError("script reload boundary")),
            ),
            pytest.raises(RuntimeError, match="script reload boundary"),
        ):
            await orchestrator._apply_config_update_plan(current_config, plan)

        assert orchestrator.config is current_config
        assert runtime.manager.worker_backend is old_backend
        assert runtime._current_worker_lease is lease

    @pytest.mark.asyncio
    async def test_config_update_reopens_script_calls_when_startup_maintenance_cancellation_fails(
        self,
        tmp_path: Path,
    ) -> None:
        """A post-boundary reload failure reopens running scripts' calls before it escapes."""
        current_config = _runtime_bound_config(Config(), tmp_path)
        new_config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(current_config), config=current_config)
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
        runtime = orchestrator.script_runtime
        completed_configs: list[Config] = []

        async def reopen_script_calls(_runtime: object) -> None:
            completed_configs.append(orchestrator.config)

        with (
            patch.object(
                orchestrator._startup_maintenance,
                "cancel",
                new=AsyncMock(side_effect=RuntimeError("maintenance cancellation failed")),
            ),
            patch.object(type(runtime), "reopen_script_calls", new=reopen_script_calls),
            pytest.raises(RuntimeError, match="maintenance cancellation failed"),
        ):
            await orchestrator._apply_config_update_plan(current_config, plan)

        assert completed_configs == [current_config]

    @pytest.mark.asyncio
    async def test_config_update_reopens_script_calls_with_new_config_after_commit_failure(
        self,
        tmp_path: Path,
    ) -> None:
        """A failure after commit reopens running scripts' calls only once the new config is published to bots."""
        current_config = _runtime_bound_config(Config(), tmp_path)
        new_config = _runtime_bound_config(Config(), tmp_path)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(current_config), config=current_config)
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
        runtime = orchestrator.script_runtime
        completed_configs: list[Config] = []

        async def reopen_script_calls(_runtime: object) -> None:
            completed_configs.append(orchestrator.config)

        with (
            patch.object(type(runtime), "apply_update_plan", new=AsyncMock()),
            patch.object(orchestrator._startup_maintenance, "cancel", new=AsyncMock(return_value=False)),
            patch.object(type(runtime), "reopen_script_calls", new=reopen_script_calls),
            patch.object(
                orchestrator,
                "_sync_mcp_manager",
                new=AsyncMock(side_effect=RuntimeError("post-commit failure")),
            ),
            pytest.raises(RuntimeError, match="post-commit failure"),
        ):
            await orchestrator._apply_config_update_plan(current_config, plan)

        assert completed_configs == [new_config, new_config]

    @pytest.mark.asyncio
    async def test_run_with_retry_can_skip_runtime_state_updates(self) -> None:
        """Background retries must not flip a ready runtime back to startup state."""
        reset_runtime_state()
        set_runtime_ready()
        attempts = 0

        async def _operation() -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                msg = "boom"
                raise RuntimeError(msg)

        await run_with_retry(
            "background retry",
            _operation,
            update_runtime_state=False,
            initial_delay_seconds=0,
            max_delay_seconds=0,
        )

        state = get_runtime_state()
        assert attempts == 2
        assert state.phase == "ready"
        assert state.detail is None
        reset_runtime_state()

    @pytest.mark.asyncio
    async def test_publishing_a_reload_refreshes_every_bots_derived_state_before_any_presence_update(
        self,
        tmp_path: Path,
    ) -> None:
        """Publication itself refreshes what every running bot derives, and a presence failure blocks no other bot."""
        new_config = Config(defaults={"enable_streaming": False})
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
        first_bot = _mock_managed_bot()
        second_bot = _mock_managed_bot()
        install_bots(orchestrator, {"first": first_bot, "second": second_bot})

        orchestrator._publish_config(ConfigUpdatePlan(new_config=new_config), None)

        assert orchestrator.config is new_config
        first_bot.apply_published_config.assert_called_once_with()
        second_bot.apply_published_config.assert_called_once_with()
        first_bot.refresh_presence.side_effect = RuntimeError("presence unavailable")
        previous_config = Config()
        with patch("mindroom.orchestrator.logger.exception") as mock_log_exception:
            await orchestrator._refresh_running_bots(previous_config)

        first_bot.refresh_presence.assert_awaited_once_with()
        second_bot.refresh_presence.assert_awaited_once_with()
        # A presence failure leaves the bot's server state, such as its role, to be published.
        first_bot.refresh_server_state.assert_awaited_once_with(previous_config)
        second_bot.refresh_server_state.assert_awaited_once_with(previous_config)
        mock_log_exception.assert_called_once_with("bot_presence_update_failed", agent="first")

    @pytest.mark.asyncio
    async def test_a_reload_writes_every_bots_server_state_at_once(self, tmp_path: Path) -> None:
        """A slow homeserver holds the reload for one publish timeout, not one per running bot."""
        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
        bots = {name: _mock_managed_bot() for name in ("first", "second", "third")}
        install_bots(orchestrator, bots)
        started: list[str] = []
        all_started = asyncio.Event()
        answered = asyncio.Event()

        def slow_write(name: str) -> AsyncMock:
            async def write(_previous_config: Config) -> None:
                started.append(name)
                if len(started) == len(bots):
                    all_started.set()
                await answered.wait()

            return AsyncMock(side_effect=write)

        for name, bot in bots.items():
            bot.refresh_server_state = slow_write(name)
        refresh = asyncio.create_task(orchestrator._refresh_running_bots(Config()))
        try:
            await asyncio.wait_for(all_started.wait(), timeout=1)
        finally:
            answered.set()
            await refresh
        assert sorted(started) == ["first", "second", "third"]

    def test_publishing_a_reload_gives_every_bot_the_new_hook_registry(self, tmp_path: Path) -> None:
        """Bots kept through a plugin reload dispatch hooks through the registry the reload committed."""
        config = _runtime_bound_config(
            Config(agents={name: AgentConfig(display_name=name) for name in ("first", "second")}),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
        bots = {
            name: AgentBot(
                AgentMatrixUser(
                    agent_name=name,
                    user_id=f"@mindroom_{name}:localhost",
                    display_name=name,
                    password=TEST_PASSWORD,
                ),
                rooms=[],
                orchestrator=orchestrator,
            )
            for name in ("first", "second")
        }
        install_bots(orchestrator, bots)

        orchestrator._publish_config(
            ConfigUpdatePlan(new_config=config),
            _StagedPlugins(PluginGeneration(), ((), {})),
        )

        new_hook_registry = config_plugins(config, orchestrator.runtime_paths).hooks
        assert orchestrator.hook_registry is new_hook_registry
        assert all(bot.hook_registry is new_hook_registry for bot in bots.values())

    @pytest.mark.asyncio
    async def test_update_config_syncs_runtime_services_when_running(self, tmp_path: Path) -> None:
        """Hot reload should sync runtime services without global knowledge refresh work."""
        current_config = _runtime_bound_config(
            Config(server_emoji={"enabled": True}, defaults={"enable_streaming": True}),
            tmp_path,
        )
        new_config = _runtime_bound_config(
            Config(server_emoji={"enabled": True}, defaults={"enable_streaming": False}),
            tmp_path,
        )
        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=current_config,
        )
        orchestrator.running = True
        router_bot = MagicMock()
        router_bot.refresh_presence = AsyncMock()
        router_bot.refresh_server_state = AsyncMock()
        install_bots(orchestrator, {"router": router_bot})

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()) as mock_sync_runtime,
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is False
        mock_sync_runtime.assert_awaited_once_with(new_config, previous_config=current_config)

    @pytest.mark.asyncio
    async def test_sync_runtime_support_services_rebinds_approval_cards(self, tmp_path: Path) -> None:
        """The approval manager keeps its books in one journal principal, with no bot to take the store from."""
        config = _runtime_bound_config(
            Config(
                agents={"calculator": AgentConfig(display_name="CalculatorAgent", rooms=["!test:localhost"])},
                models={"default": ModelConfig(provider="openai", id="test-model")},
            ),
            tmp_path,
        )
        runtime_paths = runtime_paths_for(config)
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=config)
        store = initialize_approval_store_for_test(runtime_paths, cards=MagicMock())

        try:
            with (
                patch.object(orchestrator._knowledge_source_watcher, "sync", new=AsyncMock()),
                patch.object(orchestrator._memory_auto_flush, "sync", new=AsyncMock()),
            ):
                await orchestrator._sync_runtime_support_services(config)

            assert get_approval_store() is store
            assert store.cards.principal_id == "router@@mindroom_router:localhost"
        finally:
            await shutdown_approval_runtime()

    @pytest.mark.asyncio
    async def test_update_config_uses_custom_config_path(self, tmp_path: Path) -> None:
        """Hot reload should keep reading the orchestrator's custom config path."""
        config_path = tmp_path / "custom-config.yaml"
        current_config = _mock_cfg(source_fingerprint=None)
        current_config.administrators = []
        current_config.event_journal = EventJournalConfig()
        new_config = _mock_cfg(source_fingerprint=None)
        new_config.administrators = []
        # The same journal, because a *changed* one is refused before the
        # reload reaches the support-only apply path under test here.
        new_config.event_journal = current_config.event_journal

        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=resolve_runtime_paths(
                config_path=config_path,
                storage_path=tmp_path,
                process_env={},
            ),
            config=current_config,
            api_enabled=False,
        )
        plan = ConfigUpdatePlan(new_config=new_config, reply_authorization_changed=True)
        reload_steps: list[str] = []

        async def reopen_script_calls(_runtime: object) -> None:
            assert orchestrator.config is new_config
            reload_steps.append("reopen calls")

        async def finish_reload() -> None:
            # New script launches read the applied config, so the fence ends only once the reload is published.
            assert orchestrator.config_reload.fully_applied_config is new_config
            reload_steps.append("end launch fence")

        with (
            patch(
                "mindroom.orchestration.config_lifecycle.load_config_attempt",
                return_value=published_config_load(new_config),
            ) as mock_load_config,
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                return_value=plan,
            ) as mock_build_plan,
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()) as mock_sync_support,
            patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock(return_value=set())),
            patch.object(type(orchestrator.script_runtime), "reopen_script_calls", new=reopen_script_calls),
            patch.object(orchestrator.config_reload, "finish_reload", new=finish_reload),
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is False
        mock_load_config.assert_called_once()
        assert mock_load_config.call_args.args[0].config_path == config_path.resolve()
        # The support-only apply path is what this test covers, so it has to be
        # the path that ran: an early refusal would satisfy the assertions above
        # without the planner or the support sync ever being reached.
        mock_build_plan.assert_called_once()
        mock_sync_support.assert_awaited_once()
        assert reload_steps == ["reopen calls", "reopen calls", "end launch fence"]

    @pytest.mark.asyncio
    async def test_update_config_adopts_a_journal_edit_and_warns_that_it_waits_for_a_restart(
        self,
        tmp_path: Path,
        journal_store: EventJournalStore,
    ) -> None:
        """A journal edit is adopted, not refused, and the operator is told it is inert until restart.

        The store is opened once at startup and every bot borrows that one, and
        the update planner has no journal case, so a reload cannot move it. That
        makes refusing the whole reload the wrong answer -- it would strand every
        unrelated edit in the same save. Applying it silently is the other wrong
        answer, because the field then reads as live when it is not.
        """
        runtime_paths = TestAgentBot._runtime_paths(tmp_path)
        current_config = _mock_cfg(source_fingerprint=None)
        current_config.administrators = []
        current_config.event_journal = EventJournalConfig()
        new_config = _mock_cfg(source_fingerprint=None)
        new_config.administrators = []
        new_config.event_journal = EventJournalConfig(
            backend="postgres",
            database_url="postgresql://journal.invalid/moved",
        )
        orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths, config=current_config)
        _record_opened_event_journal(current_config.event_journal, runtime_paths=runtime_paths)
        plan = ConfigUpdatePlan(new_config=new_config, reply_authorization_changed=True)
        # The test records the configured journal without opening it.
        orchestrator._approval_cards = MagicMock(return_value=journal_store.principal("router"))

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                return_value=plan,
            ) as mock_plan,
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(config_lifecycle_module.logger, "warning") as mock_warning,
        ):
            await orchestrator.config_reload._update_config()

        mock_plan.assert_called_once(), "the reload was refused instead of applied around the inert field"
        warned = [call for call in mock_warning.call_args_list if "pending_restart" in str(call)]
        assert warned, "a journal edit that cannot take effect until restart was applied silently"
        assert orchestrator.config_reload.status.status == "restart_required"

    @pytest.mark.asyncio
    async def test_update_config_does_not_swap_hook_runtime_on_failed_reload(self, tmp_path: Path) -> None:
        """Failed reloads must leave the active hook snapshot and scheduling registry untouched."""
        current_config = _mock_cfg(source_fingerprint=None)
        current_config.administrators = []
        current_config.event_journal = MagicMock()
        new_config = _mock_cfg(source_fingerprint=None)
        new_config.administrators = []
        # The same journal config object, because a *changed* one is refused
        # outright before the reload reaches the behaviour under test here.
        new_config.event_journal = current_config.event_journal
        old_hook_registry = HookRegistry.empty()

        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=current_config,
        )
        orchestrator.hook_registry_state.registry = old_hook_registry
        plan = ConfigUpdatePlan(new_config=new_config, mindroom_user_changed=True, reply_authorization_changed=True)

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch("mindroom.orchestrator.reset_worker_launch_config") as mock_reset_launch_config,
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                side_effect=lambda **kwargs: replace(plan, plugin_changes=kwargs["plugin_changes"]),
            ),
            patch(
                "mindroom.orchestrator.prepare_managed_accounts",
                new=AsyncMock(side_effect=RuntimeError("boom")),
            ),
            pytest.raises(RuntimeError, match="boom"),
        ):
            await orchestrator.config_reload._update_config()

        assert orchestrator.config is current_config
        assert orchestrator.hook_registry is old_hook_registry
        assert orchestrator.scheduled_tasks.hooks.registry is old_hook_registry
        mock_reset_launch_config.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_config_does_not_stop_mcp_entities_before_plugin_reload_succeeds(
        self,
        tmp_path: Path,
    ) -> None:
        """Plugin reload validation must happen before any MCP-driven entity shutdown."""
        current_config = Config(
            agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
            models={"default": {"provider": "openai", "id": "test-model"}},
            plugins=["./plugins/current"],
        )
        new_config = Config(
            agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
            models={"default": {"provider": "openai", "id": "test-model"}},
            plugins=["./plugins/updated"],
        )

        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=current_config,
        )
        bot = _mock_managed_bot()
        bot.running = True
        install_bots(orchestrator, {"general": bot})
        plan = ConfigUpdatePlan(
            new_config=new_config,
        )

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                side_effect=lambda **kwargs: replace(plan, plugin_changes=kwargs["plugin_changes"]),
            ),
            patch.object(orchestrator.fleet, "stop", new=AsyncMock()) as fleet_stop,
            patch(
                "mindroom.orchestrator.prepare_plugins",
                side_effect=RuntimeError("broken plugin"),
            ),
            patch("mindroom.orchestrator.reset_worker_launch_config") as mock_reset_launch_config,
            pytest.raises(RuntimeError, match="broken plugin"),
        ):
            await orchestrator.config_reload._update_config()

        fleet_stop.assert_not_awaited()
        assert bot.running is True
        assert orchestrator.config is current_config
        mock_reset_launch_config.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_config_does_not_leak_plugin_state_before_config_commit(
        self,
        tmp_path: Path,
    ) -> None:
        """Plugin validation during config reload must not mutate live plugin state on later failure."""
        plugin_root = tmp_path / "plugins" / "updated"
        skill_dir = plugin_root / "skills" / "updated-skill"
        skill_dir.mkdir(parents=True)
        (plugin_root / "mindroom.plugin.json").write_text(
            '{"name":"updated","tools_module":"tools.py","hooks_module":"hooks.py","skills":["skills"]}',
            encoding="utf-8",
        )
        (plugin_root / "tools.py").write_text(
            "from mindroom.plugin_api import Toolkit\n"
            "from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess\nfrom mindroom.tool_system.registration import register_tool_with_metadata\n"
            "\n"
            "class UpdatedTool(Toolkit):\n"
            "    def __init__(self) -> None:\n"
            "        super().__init__(name='updated', tools=[])\n"
            "\n"
            "@register_tool_with_metadata(\n"
            "    name='updated_plugin_tool',\n"
            "    file_access=ToolFileAccess.NONE,\n"
            "    display_name='Updated Plugin Tool',\n"
            "    description='updated plugin tool',\n"
            "    category=ToolCategory.DEVELOPMENT,\n"
            ")\n"
            "def updated_plugin_tools():\n"
            "    return UpdatedTool\n",
            encoding="utf-8",
        )
        (plugin_root / "hooks.py").write_text(
            "from mindroom.plugin_api import hook\n"
            "\n"
            "@hook('message:received')\n"
            "async def audit(ctx):\n"
            "    del ctx\n"
            "    return None\n",
            encoding="utf-8",
        )
        (skill_dir / "SKILL.md").write_text(
            "---\nname: updated-skill\ndescription: demo\n---\n",
            encoding="utf-8",
        )

        current_config = _runtime_bound_config(
            Config(
                agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
                models={"default": {"provider": "openai", "id": "test-model"}},
                plugins=[],
            ),
            tmp_path,
        )
        new_config = _runtime_bound_config(
            Config(
                agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
                models={"default": {"provider": "openai", "id": "test-model"}},
                plugins=["./plugins/updated"],
            ),
            tmp_path,
        )

        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=current_config,
        )
        old_hook_registry = HookRegistry.empty()
        orchestrator.hook_registry_state.registry = old_hook_registry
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

        published = plugins_module._PUBLISHED
        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                side_effect=lambda **kwargs: replace(plan, plugin_changes=kwargs["plugin_changes"]),
            ),
            patch.object(
                orchestrator.fleet,
                "stop",
                new=AsyncMock(side_effect=RuntimeError("stop failed")),
            ),
            pytest.raises(RuntimeError, match="stop failed"),
        ):
            await orchestrator.config_reload._update_config()

        assert orchestrator.config is current_config
        assert orchestrator.hook_registry is old_hook_registry
        assert plugins_module._PUBLISHED is published
        assert "updated_plugin_tool" not in config_plugins(new_config, runtime_paths_for(new_config)).tools
        assert config_plugins(current_config, runtime_paths_for(current_config)).skill_roots == ()

    @pytest.mark.asyncio
    async def test_update_config_preserves_watcher_dirty_state_for_stale_prepared_plugin_snapshot(
        self,
        tmp_path: Path,
    ) -> None:
        """A plugin edit during staged config reload must still be seen by the watcher."""
        plugin_root = tmp_path / "plugins" / "updated"
        plugin_root.mkdir(parents=True)
        hooks_path = plugin_root / "hooks.py"
        (plugin_root / "mindroom.plugin.json").write_text(
            '{"name":"updated","hooks_module":"hooks.py","skills":[]}',
            encoding="utf-8",
        )
        hooks_path.write_text("VALUE = 1\n", encoding="utf-8")

        current_config = _runtime_bound_config(
            Config(
                agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
                models={"default": {"provider": "openai", "id": "test-model"}},
                plugins=[],
            ),
            tmp_path,
        )
        new_config = _runtime_bound_config(
            Config(
                agents={"general": {"display_name": "GeneralAgent", "model": "default"}},
                models={"default": {"provider": "openai", "id": "test-model"}},
                plugins=["./plugins/updated"],
            ),
            tmp_path,
        )

        orchestrator = _MultiAgentOrchestrator(
            runtime_paths=TestAgentBot._runtime_paths(tmp_path),
            config=current_config,
        )
        orchestrator.hook_registry_state.registry = HookRegistry.empty()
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

        async def mutate_plugin_after_prepare(*_args: object, **_kwargs: object) -> set[str]:
            hooks_path.write_text("VALUE = 2\n", encoding="utf-8")
            return set()

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch(
                "mindroom.orchestration.config_lifecycle.build_config_update_plan",
                side_effect=lambda **kwargs: replace(plan, plugin_changes=kwargs["plugin_changes"]),
            ),
            patch.object(
                orchestrator.fleet,
                "stop",
                new=AsyncMock(side_effect=mutate_plugin_after_prepare),
            ),
            patch.object(orchestrator, "_sync_mcp_manager", new=AsyncMock(return_value=set())),
            patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
            patch.object(orchestrator, "_emit_config_reloaded", new=AsyncMock()),
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is False
        loaded_hooks_module = cached_plugin_module(hooks_path.resolve())
        assert loaded_hooks_module.VALUE == 1

        changed_paths = await _collect_plugin_root_changes(
            tuple(orchestrator.plugin_watch.last_snapshot_by_root),
            orchestrator.plugin_watch.last_snapshot_by_root,
        )
        assert changed_paths == {hooks_path.resolve()}

    @pytest.mark.asyncio
    async def test_update_config_keeps_failed_new_bot_and_schedules_retry(self, tmp_path: Path) -> None:
        """Hot reload should retain failed bots and retry them instead of dropping them."""
        old_config = _runtime_bound_config(
            Config(
                agents={
                    "general": {
                        "display_name": "GeneralAgent",
                        "role": "General assistant",
                        "model": "default",
                        "rooms": ["lobby"],
                    },
                },
                models={"default": {"provider": "openai", "id": "test-model"}},
            ),
            tmp_path,
        )
        new_config = _runtime_bound_config(
            Config(
                agents={
                    "general": {
                        "display_name": "GeneralAgent",
                        "role": "General assistant",
                        "model": "default",
                        "rooms": ["lobby"],
                    },
                    "coach": {
                        "display_name": "Coach",
                        "role": "Coaching assistant",
                        "model": "default",
                        "rooms": ["lobby"],
                    },
                },
                models={"default": {"provider": "openai", "id": "test-model"}},
            ),
            tmp_path,
        )

        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=old_config)
        orchestrator.running = True

        router_bot = MagicMock()
        router_bot.refresh_presence = AsyncMock()
        router_bot.refresh_server_state = AsyncMock()
        router_bot.recover_pending_turn_journal_events = AsyncMock()
        general_bot = MagicMock()
        general_bot.refresh_presence = AsyncMock()
        general_bot.refresh_server_state = AsyncMock()
        install_bots(orchestrator, {"router": router_bot, "general": general_bot})

        new_bot = MagicMock()
        new_bot.agent_name = "coach"
        new_bot.running = False
        new_bot.start = AsyncMock(side_effect=RuntimeError("start failed"))
        new_bot.ensure_rooms = AsyncMock(side_effect=AssertionError("ensure_rooms called on failed bot"))

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch(
                "mindroom.orchestration.config_updates._get_changed_agents",
                return_value=set(),
            ),
            patch("mindroom.orchestrator.create_bot_for_entity", return_value=new_bot),
            patch(
                "mindroom.orchestrator.prepare_managed_accounts",
                new=AsyncMock(
                    return_value={
                        "coach": AgentMatrixUser(
                            agent_name="coach",
                            user_id="@mindroom_coach:localhost",
                            display_name="CoachAgent",
                            password=TEST_PASSWORD,
                        ),
                    },
                ),
            ),
            patch.object(orchestrator.fleet, "schedule_retries") as mock_schedule_retry,
            patch.object(orchestrator._memory_auto_flush, "sync", new=AsyncMock()),
            patch.object(orchestrator._rooms, "ensure_rooms_exist", new=AsyncMock()),
            patch.object(orchestrator._rooms, "_ensure_room_invitations", new=AsyncMock()),
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is True
        assert orchestrator.agent_bots["coach"] is new_bot
        new_bot.ensure_rooms.assert_not_awaited()
        mock_schedule_retry.assert_called_once_with(["coach"])

    @pytest.mark.asyncio
    async def test_update_config_keeps_permanently_failed_new_bot_without_retry(self, tmp_path: Path) -> None:
        """Hot reload should retain permanently failed bots without scheduling retries."""
        old_config = _runtime_bound_config(
            Config(
                agents={
                    "general": {
                        "display_name": "GeneralAgent",
                        "role": "General assistant",
                        "model": "default",
                        "rooms": ["lobby"],
                    },
                },
                models={"default": {"provider": "openai", "id": "test-model"}},
            ),
            tmp_path,
        )
        new_config = _runtime_bound_config(
            Config(
                agents={
                    "general": {
                        "display_name": "GeneralAgent",
                        "role": "General assistant",
                        "model": "default",
                        "rooms": ["lobby"],
                    },
                    "coach": {
                        "display_name": "Coach",
                        "role": "Coaching assistant",
                        "model": "default",
                        "rooms": ["lobby"],
                    },
                },
                models={"default": {"provider": "openai", "id": "test-model"}},
            ),
            tmp_path,
        )

        orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=old_config)
        orchestrator.running = True

        router_bot = MagicMock()
        router_bot.refresh_presence = AsyncMock()
        router_bot.refresh_server_state = AsyncMock()
        router_bot.recover_pending_turn_journal_events = AsyncMock()
        general_bot = MagicMock()
        general_bot.refresh_presence = AsyncMock()
        general_bot.refresh_server_state = AsyncMock()
        install_bots(orchestrator, {"router": router_bot, "general": general_bot})

        new_bot = MagicMock()
        new_bot.agent_name = "coach"
        new_bot.running = False
        new_bot.start = AsyncMock(side_effect=PermanentMatrixStartupError("boom"))
        new_bot.ensure_rooms = AsyncMock(side_effect=AssertionError("ensure_rooms called on failed bot"))

        with (
            patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
            patch("mindroom.orchestrator.prepare_plugins", return_value=PluginGeneration()),
            patch(
                "mindroom.orchestration.config_updates._get_changed_agents",
                return_value=set(),
            ),
            patch("mindroom.orchestrator.create_bot_for_entity", return_value=new_bot),
            patch(
                "mindroom.orchestrator.prepare_managed_accounts",
                new=AsyncMock(
                    return_value={
                        "coach": AgentMatrixUser(
                            agent_name="coach",
                            user_id="@mindroom_coach:localhost",
                            display_name="CoachAgent",
                            password=TEST_PASSWORD,
                        ),
                    },
                ),
            ),
            patch.object(orchestrator.fleet, "schedule_retries") as mock_schedule_retry,
            patch.object(orchestrator._memory_auto_flush, "sync", new=AsyncMock()),
            patch.object(orchestrator._rooms, "ensure_rooms_exist", new=AsyncMock()),
            patch.object(orchestrator._rooms, "_ensure_room_invitations", new=AsyncMock()),
        ):
            updated = await orchestrator.config_reload._update_config()

        assert updated is True
        assert orchestrator.agent_bots["coach"] is new_bot
        new_bot.ensure_rooms.assert_not_awaited()
        mock_schedule_retry.assert_called_once_with([])


@pytest.mark.asyncio
async def test_shutdown_must_stop_startup_before_releasing_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup cannot acquire runtime resources once core teardown has begun."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data")
    orchestrator = orchestrator_module._MultiAgentOrchestrator(runtime_paths=paths, config=Config())
    homeserver_wait_started = asyncio.Event()
    homeserver_available = asyncio.Event()
    acquired_after_teardown = []
    teardown_started = False

    async def wait_for_homeserver(**_kwargs: object) -> None:
        homeserver_wait_started.set()
        await homeserver_available.wait()

    async def initialize(**_kwargs: object) -> None:
        # Production initialize acquires its journal and MCP manager at this seam.
        acquired_after_teardown.append(teardown_started)
        await asyncio.Event().wait()

    async def stop() -> None:
        nonlocal teardown_started
        teardown_started = True
        orchestrator._runtime_shutdown_event.set()
        # A homeserver becoming reachable while teardown awaits another owner.
        homeserver_available.set()
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    monkeypatch.setattr(orchestrator_module, "wait_for_matrix_homeserver", wait_for_homeserver)
    monkeypatch.setattr(orchestrator, "initialize", initialize)
    monkeypatch.setattr(orchestrator, "stop", stop)
    startup = asyncio.create_task(orchestrator.start())
    await homeserver_wait_started.wait()
    finish_shutdown = orchestrator_module._finish_runtime_shutdown
    await finish_shutdown(
        shutdown_wait_task=None,
        api_task=None,
        orchestrator_task=startup,
        auxiliary_tasks=[],
        orchestrator=orchestrator,
        stall_detector=None,
    )
    assert acquired_after_teardown == [], "Startup acquired new runtime resources after shutdown began"


@pytest.mark.asyncio
async def test_dashboard_departure_uses_live_membership_owner(tmp_path: Path) -> None:
    """A dashboard departure shares the current bot's gateway and replacement gate."""
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data", process_env={})
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=Config())
    gate = orchestrator.response_admission_gate

    async def change_membership(room_id: str, target: str) -> bool:
        assert gate.in_flight_response_count == 1
        assert (room_id, target) == ("!room:localhost", "leave")
        return True

    bot = MagicMock(running=True, change_local_membership=AsyncMock(side_effect=change_membership))
    orchestrator.fleet.add("general", bot)
    assert await orchestrator.leave_matrix_room("general", "!room:localhost")
    assert gate.in_flight_response_count == 0
    bot.change_local_membership.assert_awaited_once_with("!room:localhost", "leave")
    gate.close()
    with pytest.raises(RuntimeError, match="starting or reloading"):
        await orchestrator.leave_matrix_room("general", "!room:localhost")
    assert bot.change_local_membership.await_count == 1
    gate.reopen()
    bot.running = False
    with pytest.raises(RuntimeError, match="No running Matrix owner"):
        await orchestrator.leave_matrix_room("general", "!room:localhost")
    assert gate.in_flight_response_count == 0


@pytest.mark.asyncio
async def test_worker_shutdown_starts_after_owner_fencing_and_before_runtime_drains(tmp_path: Path) -> None:
    """API drain leaves worker starts alone; process stop fences owners before waking their worker waits."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    steps: list[str] = []
    stop_fleet = orchestrator.fleet.stop_all
    begin_shutdown = orchestrator.begin_shutdown

    def fence_api() -> None:
        steps.append("api fence")
        begin_shutdown()

    async def stop_fleet_after_workers() -> _FleetShutdown:
        steps.append("fleet")
        return await stop_fleet()

    with (
        patch.object(orchestrator, "begin_shutdown", side_effect=fence_api),
        patch.object(orchestrator.fleet, "begin_process_shutdown", side_effect=lambda: steps.append("fleet fence")),
        patch.object(
            type(orchestrator._tool_job_runtime),
            "begin_shutdown",
            side_effect=lambda: steps.append("job fence"),
        ),
        patch.object(
            orchestrator_module,
            "begin_primary_worker_manager_shutdown",
            side_effect=lambda: steps.append("workers"),
        ),
        patch.object(type(orchestrator._workflow_runtime), "shutdown", side_effect=lambda: steps.append("workflow")),
        patch.object(
            orchestrator.reactive_triggers,
            "stop_script_checks",
            side_effect=lambda *, drain_cleanup=True: None if drain_cleanup else steps.append("checks"),
        ),
        patch.object(type(orchestrator._script_runtime), "shutdown", side_effect=lambda: steps.append("scripts")),
        patch.object(type(orchestrator._tool_job_runtime), "quiesce", side_effect=lambda: steps.append("jobs")),
        patch.object(orchestrator.fleet, "stop_all", side_effect=stop_fleet_after_workers),
    ):
        orchestrator.begin_shutdown()
        assert steps == ["api fence"]
        steps.clear()
        await orchestrator.stop()

    before_fleet_stops = ["api fence", "fleet fence", "job fence", "workers", "workflow", "checks", "scripts", "jobs"]
    assert steps[: steps.index("fleet")] == before_fleet_stops


@pytest.mark.asyncio
async def test_tool_job_coordinator_quiescence_joins_worker_cleanup(tmp_path: Path) -> None:
    """Quiesce joins the worker without interrupting cleanup already started by begin_shutdown."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    coordinator = orchestrator._tool_job_runtime
    started, cleaning, release_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned_up = False

    async def worker() -> None:
        nonlocal cleaned_up
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()
            cleaned_up = True

    task = coordinator._task = asyncio.create_task(worker())
    try:
        await asyncio.wait_for(started.wait(), SETTLE_TIMEOUT_SECONDS)
        coordinator.begin_shutdown()
        await asyncio.wait_for(cleaning.wait(), SETTLE_TIMEOUT_SECONDS)
        quiesce = asyncio.create_task(coordinator.quiesce())
        try:
            await asyncio.sleep(0)
            assert not quiesce.done()
        finally:
            release_cleanup.set()
            await quiesce

        assert (task.cancelling(), cleaned_up) == (1, True)
    finally:
        release_cleanup.set()
        await coordinator.quiesce()


@pytest.mark.asyncio
async def test_tool_job_coordinator_cancellation_survives_expiring_timeout(tmp_path: Path) -> None:
    """Shutdown cancels the worker even if a timeout is already unwinding."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    coordinator = orchestrator._tool_job_runtime
    timeout_cleanup, release_timeout, release_if_swallowed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned_up = False

    async def worker() -> None:
        nonlocal cleaned_up
        try:
            async with asyncio.timeout(0):
                try:
                    await asyncio.Future()
                finally:
                    timeout_cleanup.set()
                    await release_timeout.wait()
        except TimeoutError:
            await release_if_swallowed.wait()
        finally:
            await asyncio.sleep(0)  # A second coordinator cancel could interrupt cleanup here.
            cleaned_up = True

    task = coordinator._task = asyncio.create_task(worker())
    try:
        await asyncio.wait_for(timeout_cleanup.wait(), SETTLE_TIMEOUT_SECONDS)
        assert task.cancelling() == 1
        coordinator.begin_shutdown()
        quiesce = asyncio.create_task(coordinator.quiesce())
        # Let quiesce reach the join before the timeout can clear its own cancellation.
        asyncio.get_running_loop().call_soon(release_timeout.set)
        try:
            done, _ = await asyncio.wait({quiesce}, timeout=SETTLE_TIMEOUT_SECONDS)
            assert quiesce in done, "Worker did not quiesce after cancellation"
        finally:
            release_if_swallowed.set()
            await quiesce

        assert (task.cancelling(), cleaned_up) == (1, True)
    finally:
        release_timeout.set()
        release_if_swallowed.set()
        await coordinator.quiesce()


@pytest.fixture
def blocked_docker_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[ToolRuntimeContext, WorkerBackend, threading.Event]]:
    """Run real Docker readiness and worker locking, with an unready container and no Docker daemon."""
    context = _script_launch_context(tmp_path, backend="docker")
    context.config.models = {"default": ModelConfig(provider="openai", id="test-model")}
    paths = context.runtime_paths
    backend, _, _ = _backend(
        monkeypatch,
        tmp_path,
        storage_root=paths.storage_root,
        runtime_paths=paths,
        config_text=context.config.model_dump_json(exclude_unset=True),
        ready_timeout_seconds=60.0,
    )
    _use_real_wait_for_ready(monkeypatch, backend)
    _install_health(monkeypatch, lambda _url: httpx.Response(503))
    monkeypatch.setattr(docker_backend_module, "_READY_POLL_INTERVAL_SECONDS", 60.0)
    waiting = threading.Event()
    wait = backend._shutdown_event.wait

    def observe_wait(timeout: float | None = None) -> bool:
        waiting.set()
        return wait(timeout)

    monkeypatch.setattr(backend._shutdown_event, "wait", observe_wait)
    configured = ConfiguredWorkerBackend(signature=("docker",), cleanup_signature=("docker",), build=lambda _: backend)
    with (
        bound_worker_launch_config(context.config),
        workers_runtime_module._lease_primary_worker_manager(paths, configured) as manager,
    ):
        yield context, manager, waiting


async def _stop_with_blocked_worker(orchestrator: _MultiAgentOrchestrator, waiting: threading.Event) -> None:
    stop = None
    try:
        assert await asyncio.to_thread(waiting.wait, SETTLE_TIMEOUT_SECONDS), "Docker did not reach its readiness wait"
        stop = asyncio.create_task(orchestrator.stop())
        await asyncio.wait_for(asyncio.shield(stop), timeout=2.0)
    finally:
        if stop is None or not stop.done():
            # Failure cleanup only: wake the real readiness event so a regression doesn't hang test teardown.
            workers_runtime_module.begin_primary_worker_manager_shutdown()
            await (orchestrator.stop() if stop is None else stop)


@pytest.mark.asyncio
@pytest.mark.parametrize("workflow", [True, False], ids=["workflow", "standalone"])
async def test_stop_drains_script_launch_blocked_in_docker_readiness(
    blocked_docker_worker: tuple[ToolRuntimeContext, WorkerBackend, threading.Event],
    *,
    workflow: bool,
) -> None:
    """Stop wakes readiness before joining launch admission or retiring the workflow attempt's worker."""
    context, backend, waiting = blocked_docker_worker
    orchestrator = _MultiAgentOrchestrator(runtime_paths=context.runtime_paths, config=context.config)
    initialize_approval_store_for_test(context.runtime_paths)
    scripts = orchestrator._script_runtime
    scripts.bind_api("http://primary.test/api/script-gateway")
    scripts.manager.worker_backend = backend
    if workflow:
        engine = orchestrator.workflow_engine
        engine.owner_access = lambda _run: context
        source = {"source": "def main(args): return args"}
        run = await reserve_workflow(WorkflowLimits(), engine, context, "owner", source)
        launch = asyncio.create_task(engine.launch(run.run_id, context))
    else:
        launch = asyncio.create_task(scripts.manager.run(context, source="print('hello')"))

    try:
        await _stop_with_blocked_worker(orchestrator, waiting)
    finally:
        [launched] = await asyncio.gather(launch, return_exceptions=True)

    [attempt] = scripts.store.list_runs()
    assert (attempt.state, attempt.cancellation_reason) == (ScriptRunState.INTERRUPTED, RUNTIME_SHUTDOWN)
    if workflow:
        assert isinstance(launched, WorkflowRun)
        assert (launched.state, launched.attempt, launched.script_run_id) == (WorkflowRunState.STARTING, 0, None)
    else:
        assert isinstance(launched, ScriptRuntimeNotReadyError)


@pytest.mark.asyncio
async def test_stop_interrupts_tool_job_blocked_in_docker_readiness(
    blocked_docker_worker: tuple[ToolRuntimeContext, WorkerBackend, threading.Event],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel the managed operation before waking its owned synchronous leaf, so the job isn't failed."""
    context, backend, waiting = blocked_docker_worker
    context.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=True)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=context.runtime_paths, config=context.config)
    coordinator = orchestrator._tool_job_runtime
    monkeypatch.setattr(type(coordinator), "_grant", lambda _self, _job: "allowed")
    await coordinator.initialize()
    runtime = coordinator.runtime
    worker_key = resolve_worker_key("user_agent", context.execution_identity)
    assert worker_key is not None
    spec = WorkerSpec(worker_key, private_agent_names=frozenset())

    async def operation() -> BackgroundOutcome:
        async with owned_sync_tool_completion(JOB_CALL_EXECUTOR):
            await run_sync_tool_entrypoint(partial(backend.ensure_worker, spec))
        return BackgroundOutcome("completed", "done")

    job = await start_job(
        runtime,
        "job",
        tool_name="tool",
        depth=0,
        adapter={},
        owner=context.execution_identity,
        operation=operation,
    )
    await _stop_with_blocked_worker(orchestrator, waiting)

    stopped = runtime.retained_job(job.job_id)
    assert stopped is not None
    assert stopped.status == "interrupted"


@pytest.mark.asyncio
async def test_shutdown_fails_room_grants_closed(tmp_path: Path) -> None:
    """Once every bot stopped, room grants are revoked, so nothing left running can act on them."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())

    with patch.object(orchestrator.agent_reply_membership_sync, "invalidate") as invalidate:
        await orchestrator.stop()

    invalidate.assert_called_once_with(orchestrator.config, reason="shutdown")


@pytest.mark.asyncio
async def test_shutdown_ends_the_grant_refresh_in_flight(tmp_path: Path) -> None:
    """No bot owns the grant refresh, so the runtime itself cancels it and waits for its end at process shutdown."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    ended: list[str] = []

    async def held_refresh() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            ended.append("refresh")

    with patch.object(orchestrator, "refresh_agent_reply_memberships", side_effect=held_refresh) as refresh:
        orchestrator.agent_reply_membership_sync.request_refresh(orchestrator.config, refresh)
        await _await_until(lambda: refresh.await_count == 1)

        await asyncio.wait_for(orchestrator.stop(), 10)

    assert ended == ["refresh"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["published", "read_failed", "superseded", "voided"])
async def test_grant_refresh_follow_up_runs_only_after_a_publication(tmp_path: Path, outcome: str) -> None:
    """A voided refresh changed no grant: only the invite retry that room setup relies on still runs."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    bot = MagicMock(revoke_reply_authorized_calls=AsyncMock())
    install_bots(orchestrator, {"code": bot})

    with (
        patch.object(orchestrator.agent_reply_memberships, "refresh", return_value=outcome),
        patch.object(orchestrator.turn_recovery, "schedule") as recover_turns,
    ):
        assert await orchestrator.refresh_agent_reply_memberships() == outcome

    published = outcome != "voided"
    bot.schedule_pending_invite_reconciliation.assert_called_once_with()
    assert recover_turns.call_count == published
    assert bot.personal_room_reply_memberships_published.call_count == published
    assert bot.revoke_reply_authorized_calls.await_count == published
    assert bot.schedule_reply_authorized_call_reconciliation.call_count == published


@pytest.mark.asyncio
async def test_grant_refresh_reads_through_the_synced_bots_only(tmp_path: Path) -> None:
    """A refresh is given the clients of the bots whose own sync is live; without one it still runs and grants nothing."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    live = {"running": True, "accepting_work": True, "revoke_reply_authorized_calls": AsyncMock()}
    synced = MagicMock(observes_room_members=True, **live)
    starting = MagicMock(observes_room_members=False, **live)
    clients: list[list[MagicMock]] = []

    async def refresh(_config: Config, _runtime_paths: RuntimePaths, observers: Callable[[], tuple]) -> None:
        clients.append(observers()[0])

    with patch.object(orchestrator.agent_reply_memberships, "refresh", side_effect=refresh):
        await orchestrator.refresh_agent_reply_memberships()
        install_bots(orchestrator, {"synced": synced, "starting": starting})
        await orchestrator.refresh_agent_reply_memberships()

    assert clients == [[], [synced.client]]


@pytest.mark.asyncio
async def test_reload_that_changes_reply_access_fails_room_grants_closed(tmp_path: Path) -> None:
    """A reload that changes who may be answered revokes room grants under the published config until a refresh."""
    current_config = _runtime_bound_config(Config(server_emoji={"enabled": True}), tmp_path)
    new_config = _runtime_bound_config(
        Config(
            server_emoji={"enabled": True},
            router=RouterConfig(access=ResponderAccessConfig(current_room_members=False)),
        ),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=current_config)
    orchestrator.running = True
    router_bot = MagicMock()
    router_bot.refresh_presence = AsyncMock()
    router_bot.refresh_server_state = AsyncMock()
    install_bots(orchestrator, {ROUTER_AGENT_NAME: router_bot})

    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(new_config)),
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch.object(orchestrator.agent_reply_membership_sync, "invalidate") as invalidate,
    ):
        await orchestrator.config_reload._update_config()

    invalidate.assert_called_once_with(new_config, reason="config_reload")


def _startable_bot(name: str, *, synced: bool = True, start: AsyncMock | None = None) -> MagicMock:
    """Return a bot double that starts and runs, and has or has not finished its first sync."""
    bot = MagicMock(agent_name=name, running=True, first_sync_complete=synced, start=start or AsyncMock())
    bot.recover_pending_turn_journal_events = AsyncMock()
    _bind_orderly_shutdown(bot)
    return bot


@contextmanager
def _matrix_free_startup(orchestrator: _MultiAgentOrchestrator) -> Iterator[AsyncMock]:
    """Let the runtime start without a homeserver, room setup, or sync loops; yield the room setup stand-in."""
    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
        patch.object(orchestrator._rooms, "setup", new=AsyncMock()) as setup,
        patch.object(orchestrator, "_sync_runtime_support_services", new=AsyncMock()),
        patch("mindroom.orchestration.entity_fleet.sync_forever_with_restart", new=AsyncMock()),
    ):
        yield setup


@pytest.mark.asyncio
@pytest.mark.parametrize("required_fails", [False, True])
async def test_startup_overlaps_optional_bots_but_waits_for_required_mcp(
    tmp_path: Path,
    *,
    required_fails: bool,
) -> None:
    """Only required dependents wait for discovery; a failed required server prevents login and schedules a retry."""
    paths = orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml")
    config = Config.model_validate(
        {
            "agents": {
                "optional": {"display_name": "Optional", "tools": ["mcp_extra"]},
                "dependent": {"display_name": "Dependent", "tools": ["mcp_needed"]},
            },
            "matrix_space": {"enabled": False},
            "mcp_servers": {
                "needed": {"transport": "stdio", "command": "unused", "required": True},
                "extra": {"transport": "stdio", "command": "unused"},
            },
        },
        context={"runtime_paths": paths},
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    syncing, optional_start, synced = asyncio.Event(), asyncio.Event(), asyncio.Event()
    dependent_start = asyncio.Event()

    async def sync_mcp(_config: Config) -> None:
        syncing.set()
        await asyncio.wait_for(optional_start.wait(), SETTLE_TIMEOUT_SECONDS)
        failed = {"needed"} if required_fails else set()
        orchestrator._mcp_manager = MagicMock(
            failed_required_server_ids=MagicMock(return_value=failed),
            failed_server_ids=MagicMock(return_value=failed),
            shutdown=AsyncMock(),
        )
        synced.set()

    async def start_optional() -> None:
        assert syncing.is_set()
        assert not synced.is_set()
        optional_start.set()
        await asyncio.wait_for((synced if required_fails else dependent_start).wait(), SETTLE_TIMEOUT_SECONDS)

    async def start_dependent() -> None:
        assert synced.is_set()
        dependent_start.set()

    optional = _startable_bot("optional", start=AsyncMock(side_effect=start_optional))
    dependent = _startable_bot("dependent", start=AsyncMock(side_effect=start_dependent))
    bots = {"optional": optional, "dependent": dependent}
    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator, "_sync_mcp_manager", side_effect=sync_mcp),
        patch(
            "mindroom.orchestrator.prepare_managed_accounts",
            return_value={name: AgentMatrixUser(name, f"@{name}:localhost", name, password=None) for name in bots},
        ),
        patch("mindroom.orchestrator.create_bot_for_entity", side_effect=lambda name, *_a, **_kw: bots[name]),
        patch.object(orchestrator.fleet, "schedule_retries") as retries,
        patch.object(orchestrator.fleet, "start_sync") as start_sync,
    ):
        await _run_orchestrator_start_until_ready(orchestrator)

    optional.start.assert_awaited_once()
    assert dependent.start.await_count == (0 if required_fails else 1)
    retries.assert_called_once_with(["dependent"] if required_fails else [])
    start_sync.assert_called_once_with([optional] if required_fails else [optional, dependent])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failing", "error"),
    [
        ("mcp", RuntimeError),
        ("bots", RuntimeError),
        ("mcp", asyncio.CancelledError),
        ("bots", asyncio.CancelledError),
        ("startup", asyncio.CancelledError),
    ],
)
async def test_failed_startup_drains_both_parallel_tasks(
    tmp_path: Path,
    failing: str,
    error: type[BaseException],
) -> None:
    """Either child failure or cancellation of startup must await both branches' asynchronous cleanup."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    entered = {name: asyncio.Event() for name in ("mcp", "bots")}
    cleaned: set[str] = set()

    async def branch(name: str, _arg: object) -> None:
        entered[name].set()
        try:
            await entered["bots" if name == "mcp" else "mcp"].wait()
            if name == failing:
                raise error
            if failing == "startup" and name == "mcp":
                startup.cancel()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            cleaned.add(name)

    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", new=AsyncMock()),
        patch.object(orchestrator, "initialize", new=AsyncMock()),
        patch.object(orchestrator, "_sync_mcp_manager", side_effect=partial(branch, "mcp")),
        patch.object(orchestrator.fleet, "try_start", side_effect=partial(branch, "bots")),
    ):
        startup = asyncio.create_task(orchestrator._start_runtime())
        with pytest.raises(error):
            await asyncio.wait_for(startup, SETTLE_TIMEOUT_SECONDS)

    assert cleaned == entered.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_startup", [False, True], ids=["mcp-fails", "startup-cancelled"])
async def test_parallel_startup_waits_for_every_bot_to_finish_cancellation(
    tmp_path: Path,
    *,
    cancel_startup: bool,
) -> None:
    """A fast bot's cancellation must not let startup leave a sibling's session cleanup running."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    fast_started, slow_started, discovering = asyncio.Event(), asyncio.Event(), asyncio.Event()
    fail_mcp, cleaning, release_cleanup, cleaned = (asyncio.Event() for _ in range(4))
    slow_task: asyncio.Task | None = None

    async def start_fast() -> None:
        fast_started.set()
        await asyncio.Event().wait()

    async def start_slow() -> None:
        nonlocal slow_task
        slow_task = asyncio.current_task()
        slow_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release_cleanup.wait()
            cleaned.set()

    async def sync_mcp(_config: Config) -> None:
        discovering.set()
        await fail_mcp.wait()
        msg = "MCP discovery failed"
        raise RuntimeError(msg)

    for name, start in (("fast", start_fast), ("slow", start_slow)):
        orchestrator.fleet.add(name, _startable_bot(name, start=AsyncMock(side_effect=start)))

    with patch.object(orchestrator, "_sync_mcp_manager", side_effect=sync_mcp):
        startup = asyncio.create_task(orchestrator._sync_mcp_and_start_bots())
        try:
            async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
                await discovering.wait()
                await fast_started.wait()
                await slow_started.wait()
                if cancel_startup:
                    startup.cancel()
                else:
                    fail_mcp.set()
                await cleaning.wait()
            done, _ = await asyncio.wait({startup}, timeout=0.05)
            assert not done
            release_cleanup.set()
            with pytest.raises(
                asyncio.CancelledError if cancel_startup else RuntimeError,
                match=None if cancel_startup else "MCP discovery failed",
            ):
                await asyncio.wait_for(startup, SETTLE_TIMEOUT_SECONDS)
            assert cleaned.is_set()
        finally:
            release_cleanup.set()
            if not startup.done() and not startup.cancelling():
                startup.cancel()
            await asyncio.gather(startup, *([slow_task] if slow_task is not None else []), return_exceptions=True)


@pytest.mark.asyncio
async def test_starts_with_no_owner_account_when_config_has_no_rooms(tmp_path: Path) -> None:
    """A config with no room, root Space, or emoji room builds no owner bot, and the runtime still gets ready."""
    paths = orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml")
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General")}, matrix_space={"enabled": False}),
        paths,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    built: list[str] = []

    def build(entity_name: str, _user: object, _orchestrator: object, **_kwargs: object) -> MagicMock:
        built.append(entity_name)
        return _startable_bot(entity_name)

    with _matrix_free_startup(orchestrator), patch("mindroom.orchestrator.create_bot_for_entity", side_effect=build):
        await _run_orchestrator_start_until_ready(orchestrator)

    assert built == ["general"]


@pytest.mark.asyncio
async def test_owner_login_failure_does_not_block_agents(tmp_path: Path) -> None:
    """An owner account that cannot log in is retried like any entity while agents start, and its start sets up every room."""
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=TestAgentBot._runtime_paths(tmp_path),
        config=_mock_cfg(source_fingerprint=None),
    )
    owner = _startable_bot(ROUTER_AGENT_NAME, start=AsyncMock(side_effect=RuntimeError("login failed")))
    owner.running = False
    general = _startable_bot("general")
    install_bots(orchestrator, {ROUTER_AGENT_NAME: owner, "general": general})

    with (
        _matrix_free_startup(orchestrator) as setup,
        patch.object(orchestrator.fleet, "schedule_retries") as retries,
        patch("mindroom.orchestrator.cleanup_all_orphaned_bots", new=AsyncMock()) as cleanup_orphans,
    ):
        await _run_orchestrator_start_until_ready(orchestrator, wait_for_startup_maintenance=True)
        setup.assert_awaited_once_with([general])
        cleanup_orphans.assert_not_awaited()
        owner.running = general.running = True
        await orchestrator._setup_rooms_after_retry(ROUTER_AGENT_NAME)

    retries.assert_called_once_with([ROUTER_AGENT_NAME])
    assert setup.await_args_list[-1].args == ([owner, general],)
    cleanup_orphans.assert_awaited_once_with(owner.client, orchestrator.config, orchestrator.runtime_paths)


@pytest.mark.asyncio
async def test_owner_retry_runs_orphaned_bot_cleanup_even_when_room_setup_fails(tmp_path: Path) -> None:
    """Owner startup via background retry still cleans orphaned bots if subsequent room setup raises."""
    orchestrator = _MultiAgentOrchestrator(
        runtime_paths=TestAgentBot._runtime_paths(tmp_path),
        config=_mock_cfg(source_fingerprint=None),
    )
    owner = _startable_bot(ROUTER_AGENT_NAME)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: owner})

    with (
        patch.object(
            orchestrator,
            "_set_up_rooms_then_bind",
            new=AsyncMock(side_effect=RuntimeError("room setup failed")),
        ),
        patch("mindroom.orchestrator.cleanup_all_orphaned_bots", new=AsyncMock()) as cleanup_orphans,
        pytest.raises(RuntimeError, match="room setup failed"),
    ):
        await orchestrator._setup_rooms_after_retry(ROUTER_AGENT_NAME)

    cleanup_orphans.assert_awaited_once_with(owner.client, orchestrator.config, orchestrator.runtime_paths)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (PermanentStartupError("localpart is taken"), "permanently_failed_entities"),
        (RuntimeError("homeserver unavailable"), "retryable_entities"),
    ],
)
async def test_owner_account_failure_is_only_the_owners_start_failure(
    tmp_path: Path,
    error: Exception,
    outcome: str,
) -> None:
    """An owner account that cannot be prepared fails the owner's start alone, in the fleet's own outcome."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    owner, general = _startable_bot(ROUTER_AGENT_NAME), _startable_bot("general")
    owner.agent_user = AgentMatrixUser(ROUTER_AGENT_NAME, "@mindroom_router:localhost", "MindRoom", password=None)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: owner, "general": general})

    with patch("mindroom.orchestrator.prepare_owner_account", new=AsyncMock(side_effect=error)) as prepare:
        results = await orchestrator.fleet.try_start(orchestrator.fleet.names)

    assert results.started_bots == [general]
    assert getattr(results, outcome) == [ROUTER_AGENT_NAME]
    owner.start.assert_not_awaited()
    prepare.assert_awaited_once_with(orchestrator.config, orchestrator.runtime_paths)
    assert orchestrator.agent_bots[ROUTER_AGENT_NAME] is owner


@pytest.mark.asyncio
async def test_owner_bot_is_built_from_the_account_its_start_prepared(tmp_path: Path) -> None:
    """A homeserver may register another ID than the generated one; the owner's bot, and its room setup, run as it."""
    paths = orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml")
    config = bind_runtime_paths(Config(agents={"general": AgentConfig(display_name="General", rooms=["lobby"])}), paths)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    guessed = AgentMatrixUser(ROUTER_AGENT_NAME, "@mindroom_router:localhost", "MindRoom", password=None)
    install_bots(orchestrator, {ROUTER_AGENT_NAME: AgentBot(guessed, rooms=[], orchestrator=orchestrator)})
    returned = AgentMatrixUser(ROUTER_AGENT_NAME, "@owner_7:localhost", "MindRoom", password=TEST_PASSWORD)

    with (
        patch("mindroom.orchestrator.prepare_owner_account", new=AsyncMock(return_value=returned)) as prepare,
        patch.object(AgentBot, "start", autospec=True) as start,
    ):
        results = await orchestrator.fleet.try_start([ROUTER_AGENT_NAME])
        # A later start of the same bot prepares no second account.
        await orchestrator.fleet.try_start([ROUTER_AGENT_NAME])

    owner = orchestrator.agent_bots[ROUTER_AGENT_NAME]
    assert results.started_bots == [owner]
    assert [call.args[0] for call in start.await_args_list] == [owner, owner]
    assert (owner.agent_user, owner.matrix_id.full_id) == (returned, "@owner_7:localhost")
    prepare.assert_awaited_once_with(config, paths)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["first_sync", "stop", "deadline", "shutdown"])
async def test_dispatch_waits_for_every_started_bot_first_sync(tmp_path: Path, ended_by: str) -> None:
    """Startup publication waits until every started bot synced once or stopped, then for one grant refresh.

    The first-sync deadline ends the wait for a bot that is still unsynced, and shutdown ends it unpublished.
    """
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    synced, slow = _startable_bot("synced"), _startable_bot("slow", synced=False)
    shutdown = asyncio.Event()
    deadline = 0.6 if ended_by == "deadline" else 600.0

    with (
        patch.object(orchestrator, "refresh_agent_reply_memberships", new=AsyncMock()) as refresh,
        patch("mindroom.orchestrator.matrix_sync_startup_timeout_seconds", return_value=deadline),
    ):
        gate = asyncio.create_task(
            orchestrator._wait_for_first_syncs(shutdown, [synced, slow], deadline=orchestrator._first_sync_deadline()),
        )
        await asyncio.sleep(0.2)
        assert not gate.done()
        refresh.assert_not_awaited()
        if ended_by == "first_sync":
            slow.first_sync_complete = True
        elif ended_by == "stop":
            slow.running = False
        elif ended_by == "shutdown":
            shutdown.set()

        assert await asyncio.wait_for(gate, 5) is (ended_by != "shutdown")
        assert refresh.await_count == (ended_by != "shutdown")
        await orchestrator.agent_reply_membership_sync.close()


@pytest.mark.asyncio
async def test_a_bot_that_never_syncs_holds_startup_only_until_the_first_sync_deadline(tmp_path: Path) -> None:
    """Startup's wait leaves the apply lock free and ends at its own deadline; the unsynced bot keeps running."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    stuck = _startable_bot("general", synced=False)
    install_bots(orchestrator, {"general": stuck})
    replacement = AsyncMock()

    async def apply_while_startup_waits() -> None:
        await asyncio.sleep(0.2)
        await orchestrator.config_reload.apply_with_response_admission(
            replacement,
            operation_name="test",
            request_is_current=lambda: True,
        )

    with (
        _matrix_free_startup(orchestrator),
        patch("mindroom.orchestrator.matrix_sync_startup_timeout_seconds", return_value=0.6),
        patch("mindroom.orchestrator.create_bot_for_entity") as rebuilt,
    ):
        applying = asyncio.create_task(apply_while_startup_waits())
        await _run_orchestrator_start_until_ready(orchestrator)
        await applying

    replacement.assert_awaited_once()
    rebuilt.assert_not_called()
    assert not stuck.first_sync_complete
    assert not orchestrator.agent_reply_membership_sync.observer_is_open(stuck.matrix_id.full_id)


@pytest.mark.asyncio
async def test_startup_maintenance_starts_after_first_syncs_and_before_runtime_ready(tmp_path: Path) -> None:
    """Startup maintenance begins only after initial syncs finish, right before marking the runtime ready."""
    orchestrator, _config, slow = _startup_waiting_for_first_sync(tmp_path)
    events: list[str] = []
    real_wait = orchestrator._wait_for_first_syncs
    real_start = orchestrator._startup_maintenance.start

    async def tracked_wait(shutdown: asyncio.Event, bots: list[Any], *, deadline: float) -> bool:
        slow.first_sync_complete = True
        result = await real_wait(shutdown, bots, deadline=deadline)
        events.append("wait_for_first_syncs")
        return result

    def tracked_start(bots: list[Any], cfg: Config, *, first_sync_deadline: float | None = None) -> None:
        assert not orchestrator._runtime_ready_event.is_set()
        events.append("startup_maintenance_start")
        real_start(bots, cfg, first_sync_deadline=first_sync_deadline)

    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator, "_wait_for_first_syncs", side_effect=tracked_wait),
        patch.object(orchestrator._startup_maintenance, "start", side_effect=tracked_start),
    ):
        await _run_orchestrator_start_until_ready(orchestrator, wait_for_startup_maintenance=True)

    assert events == ["wait_for_first_syncs", "startup_maintenance_start"]


async def _save_graph_enabled(app: FastAPI, *, enabled: bool) -> None:
    def edit(payload: dict[str, Any]) -> None:
        payload["agents"]["mind"]["knowledge_graph"] = enabled
        payload["memory"]["backend"] = "knowledge_graph" if enabled else "none"

    await asyncio.to_thread(save_edited_config, request_for(app), edit)


async def _disable_graph_and_check_retained_tool(app: FastAPI, paths: RuntimePaths) -> None:
    enabled = api_snapshot(app).runtime_config
    assert enabled is not None
    stale_tool = KnowledgeGraphTools("mind", enabled, paths, None)
    await _save_graph_enabled(app, enabled=False)
    assert await stale_tool.knowledge_graph(action="search", query="Atlas") == "The knowledge graph is not running."


async def _complete_with_graph(
    app: FastAPI,
    base_url: str,
    runtime: _MultiAgentOrchestrator,
    read: AsyncMock,
    *,
    enable_on_save: bool,
) -> None:
    query = {"model": "mind", "messages": [{"role": "user", "content": "What about Atlas?"}]}
    async with httpx.AsyncClient(base_url=base_url, trust_env=False) as client:
        if enable_on_save:
            disabled = await client.post("/v1/chat/completions", json=query)
            assert disabled.status_code == 200, disabled.text
            read.assert_not_awaited()
            # Reconciliation while OFF must not remove the binding needed by a later dashboard save.
            await runtime._knowledge_graph.sync(runtime.config)
            # The actual dashboard commit publishes while the orchestrator still serves the OFF config.
            await _save_graph_enabled(app, enabled=True)
            assert not runtime.config.knowledge_graph_agents()
        response = await client.post("/v1/chat/completions", json=query)
    assert response.status_code == 200, response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_on_save", [False, True], ids=["startup", "dashboard-off-to-on"])
async def test_embedded_completion_recalls_graph_before_matrix_is_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    enable_on_save: bool,
) -> None:
    """The first detached completion can read the lazy graph while Matrix and ingestion have not started."""
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"OPENAI_COMPAT_ALLOW_UNAUTHENTICATED": "true"},
    )
    config = bind_runtime_paths(composed_graph_config("none" if enable_on_save else "knowledge_graph"), paths)
    config.agents["mind"].knowledge_graph = not enable_on_save
    persist_entity_accounts(config, paths)
    app = openai_compat_app(paths)
    publish_api_config(app, config)
    monkeypatch.setattr(api_main, "app", app)
    model = ScriptedModel([answer("Done.")] * (2 if enable_on_save else 1))
    install_model_providers(monkeypatch, {"default": model})
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config, api_enabled=True)
    matrix_blocked, shutdown = asyncio.Event(), asyncio.Event()

    async def block_matrix(*, runtime_paths: RuntimePaths) -> None:
        assert runtime_paths == paths
        matrix_blocked.set()
        await shutdown.wait()
        raise asyncio.CancelledError

    with (
        patch("mindroom.orchestrator.wait_for_matrix_homeserver", side_effect=block_matrix),
        patch.object(KnowledgeGraphIngestionWorker, "run", new_callable=AsyncMock) as ingest,
        patch.object(GraphitiStore, "search_facts", return_value=[replace(FACT, invalid_at=None)]) as read,
    ):
        api = asyncio.create_task(_run_api_server("127.0.0.1", 0, "ERROR", runtime, shutdown))
        startup = asyncio.create_task(runtime.start())
        try:
            await asyncio.wait_for(matrix_blocked.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await _await_until(lambda: runtime.matrix_http_target is not None)
            address = get_api_server_address()
            assert address is not None
            await _complete_with_graph(app, address.base_url, runtime, read, enable_on_save=enable_on_save)
            request = model.requests[-1]
            assert any(FACT.fact in message.get_content_string() for message in request.messages)
            read.assert_awaited_once()
            assert read.await_args.kwargs == {"current_only": True}
            if enable_on_save:
                await _disable_graph_and_check_retained_tool(app, paths)
                read.assert_awaited_once()
            assert not runtime._runtime_ready_event.is_set()
            ingest.assert_not_called()
        finally:
            shutdown.set()
            startup.cancel()
            try:
                await asyncio.wait_for(api, timeout=SETTLE_TIMEOUT_SECONDS)
            finally:
                await asyncio.gather(startup, return_exceptions=True)
                await runtime.stop()
    assert knowledge_graph_store() is None


@pytest.mark.asyncio
async def test_startup_binds_lazy_graph_reads_before_admission_and_recovery(tmp_path: Path) -> None:
    """A first reply can recall the graph while room setup is blocked, without starting ingestion."""
    config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General", knowledge_graph=True)},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            knowledge_graph={"model": "default"},
        ),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
    bot = _startable_bot("general")
    install_bots(orchestrator, {"general": bot})
    rooms_blocked, replayed = asyncio.Event(), asyncio.Event()
    published, recovered = Mock(), Mock()
    publish = orchestrator.config_reload.startup_published

    def record_publication(published_config: Config) -> None:
        published(knowledge_graph_store())
        publish(published_config)

    async def block_room_setup(_bots: list[AgentBot]) -> None:
        rooms_blocked.set()
        await asyncio.Future()

    async def record_recovery() -> None:
        recovered(knowledge_graph_store())
        replayed.set()

    bot.recover_pending_turn_journal_events.side_effect = record_recovery
    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator.config_reload, "startup_published", side_effect=record_publication),
        patch.object(orchestrator._startup_maintenance, "setup_rooms_and_memberships", side_effect=block_room_setup),
        patch.object(KnowledgeGraphIngestionWorker, "run", new_callable=AsyncMock) as ingest,
        patch.object(GraphitiStore, "_run", new_callable=AsyncMock) as open_graph,
    ):
        startup = asyncio.create_task(orchestrator.start())
        try:
            await asyncio.wait_for(rooms_blocked.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(replayed.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            assert orchestrator._runtime_ready_event.is_set()
            store = knowledge_graph_store()
            assert isinstance(store, GraphitiStore)
            published.assert_called_once_with(store)
            recovered.assert_called_once_with(store)
            ingest.assert_not_called()
            open_graph.assert_not_called()
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(startup, timeout=SETTLE_TIMEOUT_SECONDS)
    assert knowledge_graph_store() is None


@pytest.mark.asyncio
async def test_initial_budget_scan_finishes_while_startup_room_setup_is_blocked(tmp_path: Path) -> None:
    """A capped requester can use a priced paid route before unrelated room setup completes."""
    paths = orchestrator_runtime_paths(tmp_path, config_path=tmp_path / "config.yaml")
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "gpt-6.2-sol", "pricing": {"input": 1, "output": 1}}},
            "budgets": {"fallback_model": "default"},
        },
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    monitor = orchestrator.budgets
    requester = "@alice:example.org"
    monitor.caps.set(requester, 10, updated_by=requester, now=monitor.clock())
    rooms_blocked = asyncio.Event()

    async def block_room_setup(_bots: list[AgentBot]) -> None:
        rooms_blocked.set()
        await asyncio.Future()

    assert not budget_allows_model_fallback(config, config, paths, monitor, requester, "default", paid_overflow=True)
    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator._startup_maintenance, "setup_rooms_and_memberships", side_effect=block_room_setup),
    ):
        startup = asyncio.create_task(orchestrator.start())
        try:
            await asyncio.wait_for(rooms_blocked.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            await _await_until(lambda: monitor.spend_ready_for(config))
            assert budget_allows_model_fallback(
                config,
                config,
                paths,
                monitor,
                requester,
                "default",
                paid_overflow=True,
            )
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(startup, timeout=SETTLE_TIMEOUT_SECONDS)


def _startup_with_due_script_check(tmp_path: Path) -> tuple[_MultiAgentOrchestrator, ReactiveTriggerStore, str]:
    """Build a ready source bot and seed its check one error away from a health notice."""
    owner, room = "@alice:localhost", "!existing:localhost"
    agent = {"display_name": "General", "tools": ["triggers", "script"], "access": {"users": [owner]}}
    config = _runtime_bound_config(
        Config.model_validate(
            {
                "agents": {"general": agent},
                "budgets": {"fallback_model": "default"},
                "models": {"default": {"provider": "openai", "id": "test-model"}},
            },
        ),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
    store = orchestrator.reactive_triggers.store
    assert store is not None
    bot = _startable_bot("general")
    bot.refresh_presence = AsyncMock()
    bot.refresh_server_state = AsyncMock()
    bot.client = make_matrix_client_mock()
    bot.client.rooms = {room: nio.MatrixRoom(room, bot.client.user_id)}
    bot.client.room_get_state_event.return_value = nio.RoomGetStateEventResponse(
        {"membership": "join"},
        "m.room.member",
        owner,
        room,
    )
    install_bots(orchestrator, {"general": bot})
    rule = ReactiveTriggerRecord(
        trigger_id="sc_startup",
        owner_user_id=owner,
        source=ScriptCheckSourceSpec(agent="general", room_id=room, source_digest="1" * 64, runtime="monty"),
        target=TriggerTargetSpec(agent="general", room_id=room, prompt="Handle the check"),
        created_at=1,
        updated_at=1,
    )
    store.create_trigger(
        rule,
        initial_script_check_checkpoint=ScriptCheckCheckpoint(
            source_utf8="def check(): return None",
            next_poll_at=0.0,
            consecutive_errors=1,
            updated_at=1,
        ),
    )
    return orchestrator, store, rule.trigger_id


async def _reload_startup_replacing_only_bot(orchestrator: _MultiAgentOrchestrator, allow_retry: asyncio.Event) -> None:
    """Replace the sole bot, fail its first login, and hold its real fleet retry until released."""
    original = orchestrator.agent_bots["general"]
    original.prepare_for_sync_shutdown = AsyncMock()
    replacement = _startable_bot("general")
    replacement.running = False
    replacement.client = original.client
    replacement.refresh_presence = AsyncMock()
    replacement.refresh_server_state = AsyncMock()

    async def start_replacement() -> None:
        if replacement.start.await_count == 1:
            msg = "transient login failure"
            raise OSError(msg)
        await allow_retry.wait()
        replacement.running = True

    replacement.start.side_effect = start_replacement
    reloaded = orchestrator.config.model_copy(deep=True)
    reloaded.defaults = reloaded.defaults.model_copy(
        update={"tool_output_auto_save_threshold_bytes": reloaded.defaults.tool_output_auto_save_threshold_bytes + 1},
    )
    with (
        patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(reloaded)),
        patch(
            "mindroom.orchestrator.prepare_managed_accounts",
            new=AsyncMock(return_value={"general": original.agent_user}),
        ),
        patch("mindroom.orchestrator.create_bot_for_entity", return_value=replacement),
        patch("mindroom.orchestration.entity_fleet.retry_delay_seconds", return_value=0),
    ):
        assert await asyncio.wait_for(orchestrator.config_reload._update_config(), SETTLE_TIMEOUT_SECONDS)
    assert orchestrator.agent_bots["general"] is replacement
    assert not replacement.running


@pytest.mark.asyncio
@pytest.mark.parametrize("reload_during_retry", ["none", "policy", "replacement"])
async def test_script_checks_recur_while_startup_room_setup_retries(  # noqa: PLR0915 - one startup, reload, and replay
    tmp_path: Path,
    reload_during_retry: str,
) -> None:
    """Only polling starts early; the durable firing and health notices wait for normal delivery."""
    orchestrator, store, trigger_id = _startup_with_due_script_check(tmp_path)
    service = orchestrator.reactive_triggers
    runner = AsyncMock(
        side_effect=[
            ScriptCheckTickOutcome(status="error", error_code="timeout"),
            ScriptCheckTickOutcome(status="ok", state={"cursor": 2}, result={"changed": True}),
        ],
    )
    service.set_script_check_runner(runner)
    clock = SimpleNamespace(time=MagicMock(return_value=time.time() - 3600))
    room_retry, rooms_ready = asyncio.Event(), asyncio.Event()

    async def retry_room_setup(_bots: list[AgentBot]) -> None:
        if setup.await_count == 1:
            msg = "unrelated room unavailable"
            raise OSError(msg)
        room_retry.set()
        await rooms_ready.wait()

    dispatch = AsyncMock(return_value=DispatchResult("delivered", "$firing"))
    notice_dispatch = AsyncMock(return_value=DispatchResult("delivered", "$notice"))
    sync_support = orchestrator._sync_runtime_support_services
    with (
        _matrix_free_startup(orchestrator) as setup,
        patch.object(orchestrator, "_sync_runtime_support_services", sync_support),
        patch("mindroom.orchestration.runtime.retry_delay_seconds", return_value=0),
        patch("mindroom.reactive_triggers.script_check_poller.time", clock),
        patch.object(service, "_script_check_poll_interval_seconds", 0.01),
        patch("mindroom.reactive_triggers.service.dispatch_reactive_trigger", dispatch),
        patch("mindroom.reactive_triggers.service.dispatch_reactive_trigger_health_notice", notice_dispatch),
    ):
        setup.side_effect = retry_room_setup
        startup = asyncio.create_task(orchestrator.start())
        try:
            await asyncio.wait_for(room_retry.wait(), SETTLE_TIMEOUT_SECONDS)
            assert orchestrator._runtime_ready_event.is_set()
            assert orchestrator._reminders._loop.running
            assert orchestrator._budgets._loop.running
            await _await_until(lambda: bool(store.list_due_health_notices()))
            first = store.get_script_check_checkpoint(trigger_id)
            assert first is not None
            assert first.last_run_at == clock.time()
            assert first.next_poll_at is not None
            clock.time.return_value = first.next_poll_at
            await _await_until(lambda: bool(store.list_firings(trigger_id=trigger_id)))
            second = store.get_script_check_checkpoint(trigger_id)
            assert second is not None
            assert (second.last_run_at, second.state) == (first.next_poll_at, {"cursor": 2})

            if reload_during_retry != "none":
                allow_retry = asyncio.Event()
                if reload_during_retry == "replacement":
                    await _reload_startup_replacing_only_bot(orchestrator, allow_retry)
                    assert not service._loop.running
                # A policy reload must defer delivery even if replay is still waiting for a live bot.
                reloaded = orchestrator.config.model_copy(deep=True)
                reloaded.triggers.script_check_timeout_seconds += 1
                with patch.object(
                    orchestrator.config_reload,
                    "load_config",
                    return_value=published_config_load(reloaded),
                ):
                    assert not await asyncio.wait_for(
                        orchestrator.config_reload._update_config(),
                        SETTLE_TIMEOUT_SECONDS,
                    )
                assert service._script_check_loop.running
                assert not service._loop.running
                allow_retry.set()
                await _await_until(lambda: setup.await_count == 3)  # Replayed room setup is still blocked.
                assert not service._loop.running

            (firing,) = store.list_firings(trigger_id=trigger_id)
            (notice,) = store.list_due_health_notices()
            assert (firing.status, firing.attempt_count, notice.attempt_count) == ("pending", 0, 0)
            dispatch.assert_not_awaited()
            notice_dispatch.assert_not_awaited()

            rooms_ready.set()
            await _await_until(lambda: not store.list_due_firings() and not store.list_due_health_notices())
            await service.stop()
            await service.sync(orchestrator.config)
            await service._drain_due_firings_once()
            await service._drain_due_health_notices_once()
            dispatch.assert_awaited_once()
            assert [call.kwargs["kind"] for call in notice_dispatch.await_args_list] == ["failed", "recovered"]
            assert store.list_firings(trigger_id=trigger_id)[0].status == "delivered"
            assert runner.await_count == 2
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(startup, SETTLE_TIMEOUT_SECONDS)
        assert (orchestrator._reminders._loop.running, orchestrator._budgets._loop.running) == (False, False)


@pytest.mark.asyncio
async def test_cold_start_and_reload_leave_script_checks_due_until_first_sync(tmp_path: Path) -> None:
    """Publication and a reload can finish before the first sync without spending a due tick on deferral."""
    orchestrator, store, trigger_id = _startup_with_due_script_check(tmp_path)
    service = orchestrator.reactive_triggers
    bot = orchestrator.agent_bots["general"]
    bot.first_sync_complete = False

    def checkpoint() -> ScriptCheckCheckpoint:
        cp = store.get_script_check_checkpoint(trigger_id)
        assert cp is not None
        return cp

    async def tick(*_args: object) -> ScriptCheckTickOutcome:
        if not bot.first_sync_complete:
            return ScriptCheckTickOutcome(status="deferred", error_code="runtime_unavailable")
        return ScriptCheckTickOutcome(status="ok", state={"cursor": 1})

    async def hold_rooms(_bots: list[AgentBot]) -> None:
        await asyncio.Event().wait()

    service.set_script_check_runner(tick)
    sync_support = orchestrator._sync_runtime_support_services
    with (
        _matrix_free_startup(orchestrator) as setup,
        patch.object(orchestrator, "_sync_runtime_support_services", sync_support),
        patch.object(orchestrator.agent_reply_memberships, "needs_refresh", return_value=False),
    ):
        setup.side_effect = hold_rooms
        startup = asyncio.create_task(orchestrator.start())
        try:
            await asyncio.wait_for(orchestrator.wait_until_runtime_ready(), SETTLE_TIMEOUT_SECONDS)
            reloaded = orchestrator.config.model_copy(deep=True)
            reloaded.triggers.script_check_timeout_seconds += 1
            with patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(reloaded)):
                assert not await asyncio.wait_for(orchestrator.config_reload._update_config(), SETTLE_TIMEOUT_SECONDS)
            await _await_until(lambda: not service._script_check_loop.running or checkpoint().next_poll_at != 0.0)
            assert checkpoint().next_poll_at == 0.0
            setup.assert_not_awaited()

            bot.first_sync_complete = True
            await _await_until(lambda: setup.await_count == 1 and checkpoint().state == {"cursor": 1})
            assert not service._loop.running
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(startup, SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["first_sync", "stop", "timeout"])
async def test_startup_maintenance_waits_for_first_syncs_when_membership_refresh_skipped(
    tmp_path: Path,
    ended_by: str,
) -> None:
    """When membership refresh is skipped, runtime readiness does not block yet maintenance waits for first sync."""
    orchestrator, _config, slow = _startup_waiting_for_first_sync(tmp_path)
    events: list[str] = []
    ready = asyncio.Event()
    cleanup_called = asyncio.Event()

    def mark_ready() -> None:
        events.append("set_runtime_ready")
        ready.set()

    async def enqueue_chroma(_cfg: Config) -> None:
        events.append("schedule_chroma")

    async def tracked_cleanup(_cfg: Config) -> None:
        events.append("cleanup_orphaned_bots")
        cleanup_called.set()

    async def tracked_setup(_bots: list[Any]) -> None:
        events.append("setup_rooms")

    timeout_seconds = 0.15 if ended_by == "timeout" else 10.0
    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator._knowledge_source_watcher, "schedule_chroma_migrations", side_effect=enqueue_chroma),
        patch.object(orchestrator.agent_reply_memberships, "needs_refresh", return_value=False),
        patch("mindroom.orchestrator.matrix_sync_startup_timeout_seconds", return_value=timeout_seconds),
        patch("mindroom.orchestrator.set_runtime_ready", side_effect=mark_ready),
        patch.object(orchestrator._startup_maintenance, "cleanup_orphaned_bots", side_effect=tracked_cleanup),
        patch.object(orchestrator._startup_maintenance, "setup_rooms_and_memberships", side_effect=tracked_setup),
    ):
        runtime_task = asyncio.create_task(orchestrator.start())
        try:
            await asyncio.wait_for(ready.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
            # Runtime is ready immediately without waiting for the unsynced bot,
            # while startup maintenance is still gated on the bot's initial sync.
            await asyncio.sleep(0.05)
            assert not cleanup_called.is_set()
            assert events == ["schedule_chroma", "set_runtime_ready"]

            if ended_by == "first_sync":
                slow.first_sync_complete = True
            elif ended_by == "stop":
                slow.running = False

            maintenance_task = orchestrator._startup_maintenance.task
            assert maintenance_task is not None
            await asyncio.wait_for(maintenance_task, timeout=SETTLE_TIMEOUT_SECONDS)
            await orchestrator.stop()
            await asyncio.wait_for(runtime_task, timeout=SETTLE_TIMEOUT_SECONDS)
        finally:
            if not runtime_task.done():
                runtime_task.cancel()
                with suppress(asyncio.CancelledError):
                    await runtime_task

    assert events == ["schedule_chroma", "set_runtime_ready", "cleanup_orphaned_bots", "setup_rooms"]


def _install_service_ready_hook(orchestrator: _MultiAgentOrchestrator) -> tuple[list[tuple[str, ...]], asyncio.Event]:
    """Record the joined rooms the service hook receives and signal its emission."""
    joined: list[tuple[str, ...]] = []
    emitted = asyncio.Event()

    @hook(EVENT_BOT_READY, scope="service")
    async def on_ready(ctx: AgentLifecycleContext) -> None:
        joined.append(ctx.joined_room_ids)
        emitted.set()

    orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("test-plugin", [on_ready])])
    return joined, emitted


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True], ids=["sync-completes", "shutdown-interrupts"])
async def test_service_ready_waits_for_first_sync_without_delaying_runtime_ready(
    tmp_path: Path,
    *,
    shutdown: bool,
) -> None:
    """Without room-based grants, readiness and recovery precede sync, but service hooks see synced room IDs."""
    config = _runtime_bound_config(
        Config(router=RouterConfig(access=ResponderAccessConfig(current_room_members=False))),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
    bot = _startable_bot("general", synced=False)
    bot.client.rooms = {}
    install_bots(orchestrator, {"general": bot})
    assert not orchestrator.agent_reply_memberships.needs_refresh(config)
    joined, emitted = _install_service_ready_hook(orchestrator)
    room_id = "!synced:localhost"
    with (
        _matrix_free_startup(orchestrator),
        patch("mindroom.orchestrator.matrix_sync_startup_timeout_seconds", return_value=60),
        patch.object(orchestrator.turn_recovery, "schedule", wraps=orchestrator.turn_recovery.schedule) as recovery,
    ):
        runtime = asyncio.create_task(orchestrator.start())
        try:
            await asyncio.wait_for(orchestrator.wait_until_runtime_ready(), SETTLE_TIMEOUT_SECONDS)
            assert get_runtime_state().phase == "ready"
            recovery.assert_called()
            assert not bot.first_sync_complete
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(emitted.wait(), timeout=0.1)

            if shutdown:
                assert orchestrator._runtime_shutdown_event is not None
                orchestrator._runtime_shutdown_event.set()
                await asyncio.wait_for(runtime, SETTLE_TIMEOUT_SECONDS)
                assert not bot.first_sync_complete
                assert joined == []
            else:
                bot.client.rooms = {room_id: nio.MatrixRoom(room_id, "@mindroom_general:localhost")}
                bot.first_sync_complete = True
                await asyncio.wait_for(emitted.wait(), SETTLE_TIMEOUT_SECONDS)
                assert joined == [(room_id,)]
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(runtime, SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [False, True], ids=["no-grant-refresh", "grant-refresh"])
async def test_service_ready_waits_for_a_replacement_bots_first_sync(tmp_path: Path, refresh: bool) -> None:
    """A reload can end the original wait, but service readiness still needs the live fleet's room list."""
    orchestrator, _config, original = _startup_waiting_for_first_sync(tmp_path)
    original.client.rooms = {}
    replacement = _startable_bot("general", synced=False)
    replacement.client.rooms = {}
    waits: asyncio.Queue[tuple[list[AgentBot], float]] = asyncio.Queue()
    joined, emitted = _install_service_ready_hook(orchestrator)
    wait_for_sync = orchestrator._wait_for_bots_first_sync

    async def track_wait(bots: list[AgentBot], deadline: float) -> None:
        waits.put_nowait((bots, deadline))
        await wait_for_sync(bots, deadline)

    async def replace_bot() -> None:
        original.running = False
        swap_fleet_bot(orchestrator, "general", replacement)

    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator.agent_reply_memberships, "needs_refresh", return_value=refresh),
        patch.object(orchestrator, "_wait_for_bots_first_sync", side_effect=track_wait),
    ):
        runtime = asyncio.create_task(orchestrator.start())
        try:
            bots, deadline = await asyncio.wait_for(waits.get(), SETTLE_TIMEOUT_SECONDS)
            assert bots == [original]
            await orchestrator.config_reload.apply_with_response_admission(
                replace_bot,
                operation_name="test config reload",
                request_is_current=lambda: True,
            )
            await asyncio.wait_for(orchestrator.wait_until_runtime_ready(), SETTLE_TIMEOUT_SECONDS)
            assert await asyncio.wait_for(waits.get(), SETTLE_TIMEOUT_SECONDS) == ([replacement], deadline)
            assert not emitted.is_set()

            room_id = "!replacement:localhost"
            replacement.client.rooms = {room_id: nio.MatrixRoom(room_id, "@mindroom_general:localhost")}
            replacement.first_sync_complete = True
            await asyncio.wait_for(emitted.wait(), SETTLE_TIMEOUT_SECONDS)
            assert joined == [(room_id,)]
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(runtime, SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
async def test_shutdown_interrupts_service_ready_capture_blocked_on_apply_lock(tmp_path: Path) -> None:
    """Shutdown cancels the deferred capture even if a reload still holds the apply lock."""
    orchestrator, _config, _bot = _startup_waiting_for_first_sync(tmp_path)
    apply_lock, shutdown, waiting_for_lock = asyncio.Lock(), asyncio.Event(), asyncio.Event()
    acquire = apply_lock.acquire

    async def track_acquire() -> bool:
        waiting_for_lock.set()
        return await acquire()

    async with apply_lock:
        with patch.object(apply_lock, "acquire", side_effect=track_acquire):
            capture = asyncio.create_task(
                orchestrator._capture_service_bot_ready_after_first_syncs(
                    shutdown,
                    apply_lock,
                    deadline=orchestrator._first_sync_deadline(),
                ),
            )
            try:
                await asyncio.wait_for(waiting_for_lock.wait(), SETTLE_TIMEOUT_SECONDS)
                assert not capture.done()
                shutdown.set()
                assert await asyncio.wait_for(capture, SETTLE_TIMEOUT_SECONDS) is None
                assert apply_lock.locked()
            finally:
                capture.cancel()
                await asyncio.gather(capture, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("deadline", [float("-inf"), float("nan")], ids=["expired", "nan"])
async def test_service_ready_capture_logs_unsynced_bots_at_the_deadline(tmp_path: Path, deadline: float) -> None:
    """Expiration emits a warning and still permits the service hook to run."""
    orchestrator, _config, _bot = _startup_waiting_for_first_sync(tmp_path)
    _, emitted = _install_service_ready_hook(orchestrator)
    with capture_logs() as logs:
        emit = await orchestrator._capture_service_bot_ready_after_first_syncs(
            asyncio.Event(),
            asyncio.Lock(),
            deadline=deadline,
        )
    assert emit is not None
    await emit()
    assert emitted.is_set()
    assert logs == [
        {
            "event": "service_bot_ready_first_sync_timeout",
            "log_level": "warning",
            "unsynced_count": 1,
            "unsynced_bots": ["general"],
        },
    ]


@pytest.mark.asyncio
async def test_service_ready_capture_logs_failures_before_startup_waiter_drains_them(tmp_path: Path) -> None:
    """Snapshot failures are reported even though runtime startup continues without the hook."""
    orchestrator, _config, bot = _startup_waiting_for_first_sync(tmp_path)
    bot.first_sync_complete = True
    _, emitted = _install_service_ready_hook(orchestrator)
    with (
        capture_logs() as logs,
        patch("mindroom.orchestrator.service_bot_ready_emission", side_effect=RuntimeError("snapshot failed")),
    ):
        assert (
            await orchestrator._capture_service_bot_ready_after_first_syncs(
                asyncio.Event(),
                asyncio.Lock(),
                deadline=orchestrator._first_sync_deadline(),
            )
            is None
        )
    assert logs == [{"event": "service_bot_ready_capture_failed", "log_level": "error", "exc_info": True}]
    assert not emitted.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("replaced_during_wait", [False, True])
async def test_unsynced_bot_shares_one_first_sync_deadline_between_readiness_and_maintenance(
    tmp_path: Path,
    replaced_during_wait: bool,
) -> None:
    """Readiness and maintenance share one deadline unless a reload replaced bots during the initial wait."""
    orchestrator, _config, stuck = _startup_waiting_for_first_sync(tmp_path)
    cleanup_called = asyncio.Event()
    timeout_calls = 0
    seen_deadlines: list[float] = []
    real_wait = orchestrator._wait_for_bots_first_sync

    def short_timeout(_runtime_paths: object) -> float:
        nonlocal timeout_calls
        timeout_calls += 1
        return 0.06

    async def tracked_wait(bots: list[Any], deadline: float) -> None:
        seen_deadlines.append(deadline)
        if replaced_during_wait and len(seen_deadlines) == 1:
            swap_fleet_bot(orchestrator, "general", _startable_bot("general", synced=False))
            stuck.first_sync_complete = True
        await real_wait(bots, deadline)

    async def tracked_cleanup(_cfg: Config) -> None:
        cleanup_called.set()

    with (
        _matrix_free_startup(orchestrator),
        patch("mindroom.orchestrator.matrix_sync_startup_timeout_seconds", side_effect=short_timeout),
        patch.object(orchestrator, "_wait_for_bots_first_sync", side_effect=tracked_wait),
        patch.object(orchestrator._startup_maintenance, "wait_for_first_syncs", tracked_wait),
        patch.object(orchestrator._startup_maintenance, "cleanup_orphaned_bots", side_effect=tracked_cleanup),
    ):
        await _run_orchestrator_start_until_ready(orchestrator, wait_for_startup_maintenance=True)

    assert cleanup_called.is_set()
    assert len(seen_deadlines) == 2
    if replaced_during_wait:
        assert seen_deadlines[1] > seen_deadlines[0]
        assert timeout_calls == 2
    else:
        assert not stuck.first_sync_complete
        assert seen_deadlines[1] == seen_deadlines[0]
        assert timeout_calls == 1


def _startup_waiting_for_first_sync(tmp_path: Path) -> tuple[_MultiAgentOrchestrator, Config, MagicMock]:
    """Return a runtime whose one bot has not synced, so its startup waits, with the config it starts on."""
    startup_config = _runtime_bound_config(Config(server_emoji={"enabled": True}), tmp_path)
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=startup_config)
    slow = _startable_bot("general", synced=False)
    install_bots(orchestrator, {"general": slow})
    return orchestrator, startup_config, slow


@pytest.mark.asyncio
async def test_reload_cannot_start_reactive_work_before_runtime_publication(tmp_path: Path) -> None:
    """A reload that wins the apply lock during first sync must leave script admission to startup."""
    orchestrator, config, slow = _startup_waiting_for_first_sync(tmp_path)
    config.models["default"] = ModelConfig(provider="openai", id="test-model")
    config.budgets = BudgetsConfig(fallback_model="default")
    service = orchestrator.reactive_triggers
    sync_support = orchestrator._sync_runtime_support_services
    sync = AsyncMock(wraps=service.sync_script_checks)
    with (
        _matrix_free_startup(orchestrator),
        patch.object(service, "sync_script_checks", sync),
    ):
        startup = asyncio.create_task(orchestrator.start())
        try:
            await _await_until(lambda: orchestrator.running)
            await orchestrator.config_reload.apply_with_response_admission(
                partial(sync_support, config, previous_config=config),
                operation_name="test_reload_before_publication",
                request_is_current=lambda: True,
            )
            assert not orchestrator._runtime_ready_event.is_set()
            sync.assert_not_awaited()
            assert not service._loop.running

            slow.first_sync_complete = True
            await asyncio.wait_for(orchestrator.wait_until_runtime_ready(), SETTLE_TIMEOUT_SECONDS)
            await _await_until(lambda: service._script_check_loop.running)
            sync.assert_awaited_once_with(config)
            assert service._script_check_loop.running
            assert orchestrator._reminders._loop.running
            assert orchestrator._budgets._loop.running
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(startup, SETTLE_TIMEOUT_SECONDS)
        assert (orchestrator._reminders._loop.running, orchestrator._budgets._loop.running) == (False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("during_replay", [False, True], ids=["first-sync", "pending-maintenance"])
async def test_reload_defers_graph_ingestion_until_startup_maintenance(tmp_path: Path, *, during_replay: bool) -> None:
    """Reload enables lazy reads immediately but must leave the first ingestion worker to startup."""
    config = _runtime_bound_config(
        Config(
            agents={"general": AgentConfig(display_name="General", model="default")},
            models={"default": ModelConfig(provider="openai", id="test-model")},
            knowledge_graph={"model": "default"},
            server_emoji={"enabled": True},
        ),
        tmp_path,
    )
    orchestrator = _MultiAgentOrchestrator(runtime_paths=runtime_paths_for(config), config=config)
    slow = _startable_bot("general", synced=False)
    slow.prepare_for_sync_shutdown = AsyncMock()
    slow.refresh_server_state = AsyncMock()
    router = _startable_bot("router")
    router.prepare_for_sync_shutdown = AsyncMock()
    router.refresh_server_state = AsyncMock()
    bots = {"general": slow, "router": router}
    install_bots(orchestrator, bots)
    room_setup, resume_maintenance, worker_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    sync_support = orchestrator._sync_runtime_support_services

    async def rooms(_bots: object) -> None:
        room_setup.set()
        await resume_maintenance.wait()

    async def worker() -> None:
        worker_started.set()
        await asyncio.Event().wait()

    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator, "_sync_runtime_support_services", sync_support),
        patch.object(orchestrator._startup_maintenance, "setup_rooms_and_memberships", rooms),
        patch.object(KnowledgeGraphIngestionWorker, "run", side_effect=worker),
        patch(
            "mindroom.orchestrator.prepare_managed_accounts",
            new=AsyncMock(return_value={name: bot.agent_user for name, bot in bots.items()}),
        ),
        patch.object(orchestrator, "_create_managed_bot", side_effect=lambda name, _user: bots[name]),
        patch.object(orchestrator, "_cleanup_orphaned_bots", new=AsyncMock()),
        patch.object(orchestrator._startup_maintenance, "cleanup_orphaned_bots", new=AsyncMock()),
    ):
        startup = asyncio.create_task(orchestrator.start())
        try:
            await _await_until(lambda: orchestrator.running)
            if during_replay:
                slow.first_sync_complete = True
                await asyncio.wait_for(room_setup.wait(), SETTLE_TIMEOUT_SECONDS)
            reloaded = orchestrator.config.model_copy(deep=True)
            reloaded.agents["general"].knowledge_graph = True
            with patch.object(orchestrator.config_reload, "load_config", return_value=published_config_load(reloaded)):
                applied = await asyncio.wait_for(orchestrator.config_reload._update_config(), SETTLE_TIMEOUT_SECONDS)
            assert applied is not None
            assert orchestrator.config.knowledge_graph_agents()
            assert knowledge_graph_store() is not None
            assert orchestrator._knowledge_graph._loop is None
            assert not worker_started.is_set()
            slow.first_sync_complete = True
            resume_maintenance.set()
            await asyncio.wait_for(worker_started.wait(), SETTLE_TIMEOUT_SECONDS)
        finally:
            await orchestrator.stop()
            await asyncio.wait_for(startup, SETTLE_TIMEOUT_SECONDS)
    assert knowledge_graph_store() is None


@pytest.mark.asyncio
async def test_a_reload_that_fails_during_startups_first_sync_wait_keeps_the_last_good_config(tmp_path: Path) -> None:
    """Startup acknowledges under the apply lock: a reload that published its config and then failed is not last-good."""
    orchestrator, startup_config, slow = _startup_waiting_for_first_sync(tmp_path)
    failing_config = _runtime_bound_config(
        Config(
            server_emoji={"enabled": True},
            router=RouterConfig(access=ResponderAccessConfig(current_room_members=False)),
        ),
        tmp_path,
    )
    published, fail = asyncio.Event(), asyncio.Event()

    async def publish_then_fail(_current: Config, _plan: ConfigUpdatePlan) -> bool:
        orchestrator.config = failing_config
        published.set()
        await fail.wait()
        msg = "room setup failed"
        raise RuntimeError(msg)

    with (
        _matrix_free_startup(orchestrator),
        patch.object(
            orchestrator.config_reload,
            "load_config",
            return_value=published_config_load(failing_config),
        ),
        patch.object(orchestrator.config_reload, "apply_update_plan", new=publish_then_fail),
        patch("mindroom.orchestrator.set_runtime_ready") as ready,
    ):
        starting = asyncio.create_task(_run_orchestrator_start_until_ready(orchestrator))
        while not orchestrator.running:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        reload = asyncio.create_task(orchestrator.config_reload._update_config())
        await asyncio.wait_for(published.wait(), 5)
        slow.first_sync_complete = True
        await asyncio.sleep(0.3)
        # Startup neither acknowledges nor reports ready while a replacement is mid-apply.
        ready.assert_not_called()
        assert orchestrator.config_reload.fully_applied_config is startup_config
        fail.set()
        with pytest.raises(RuntimeError, match="room setup failed"):
            await reload
        await starting

    assert orchestrator.config_reload.fully_applied_config is startup_config


@pytest.mark.asyncio
async def test_shutdown_while_startup_waits_for_the_apply_lock_reports_no_readiness(tmp_path: Path) -> None:
    """A shutdown that starts while a replacement holds startup's final step leaves the runtime unacknowledged."""
    orchestrator, _startup_config, _slow = _startup_waiting_for_first_sync(tmp_path)
    _slow.first_sync_complete = True
    applying, finish = asyncio.Event(), asyncio.Event()

    async def replacement() -> None:
        applying.set()
        await finish.wait()

    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator.agent_reply_memberships, "needs_refresh", return_value=False),
        patch("mindroom.orchestrator.set_runtime_ready") as ready,
        patch("mindroom.orchestrator.service_bot_ready_emission") as service_ready,
    ):
        apply = asyncio.create_task(
            orchestrator.config_reload.apply_with_response_admission(
                replacement,
                operation_name="test",
                request_is_current=lambda: True,
            ),
        )
        await asyncio.wait_for(applying.wait(), 5)
        starting = asyncio.create_task(orchestrator._start_runtime())
        while not orchestrator.running:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        orchestrator._runtime_shutdown_event.set()
        finish.set()
        await apply
        await asyncio.wait_for(starting, 5)
        await orchestrator.stop()

    ready.assert_not_called()
    service_ready.assert_not_called()
    assert orchestrator.config_reload.fully_applied_config is None


@pytest.mark.asyncio
async def test_startup_never_retries_a_bot_a_reload_started_during_the_first_sync_wait(tmp_path: Path) -> None:
    """Initial retries are scheduled before the unlocked wait, so a reload's replacement ends its predecessor's retry."""
    orchestrator, _startup_config, slow = _startup_waiting_for_first_sync(tmp_path)
    failed = _startable_bot("helper", start=AsyncMock(side_effect=RuntimeError("login failed")))
    failed.running = False
    failed.prepare_for_sync_shutdown = AsyncMock()
    successor = _startable_bot("helper")
    install_bots(orchestrator, {"helper": failed})
    ready = asyncio.Event()

    with (
        _matrix_free_startup(orchestrator),
        patch("mindroom.orchestration.entity_fleet.retry_delay_seconds", return_value=0.05),
        patch("mindroom.orchestrator.prepare_managed_accounts", new=AsyncMock(return_value={"helper": MagicMock()})),
        patch("mindroom.orchestrator.create_bot_for_entity", return_value=successor),
        patch("mindroom.orchestrator.set_runtime_ready", side_effect=ready.set),
    ):
        runtime = asyncio.create_task(orchestrator.start())
        while not orchestrator.running:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await orchestrator.config_reload.apply_with_response_admission(
            lambda: orchestrator.fleet.replace(["helper"]),
            operation_name="test",
            request_is_current=lambda: True,
        )
        assert orchestrator.agent_bots["helper"] is successor
        slow.first_sync_complete = True
        await asyncio.wait_for(ready.wait(), SETTLE_TIMEOUT_SECONDS)
        await asyncio.sleep(0.3)
        await orchestrator.stop()
        await asyncio.wait_for(runtime, SETTLE_TIMEOUT_SECONDS)

    successor.start.assert_awaited_once()


@pytest.mark.asyncio
async def test_service_ready_hook_sees_the_runtime_startup_published_not_a_reload_mid_apply(tmp_path: Path) -> None:
    """The service bot:ready is captured with startup's acknowledgement; a reload that begins after it changes nothing."""
    orchestrator, startup_config, general = _startup_waiting_for_first_sync(tmp_path)
    general.first_sync_complete = True
    general.client.rooms = {"!startup:localhost": MagicMock()}
    reload_config = _runtime_bound_config(Config(server_emoji={"enabled": True}), tmp_path)
    seen: list[tuple[Config, tuple[str, ...]]] = []
    finalized, mid_apply, publish_room_state, ran = (asyncio.Event() for _ in range(4))

    @hook(EVENT_BOT_READY, scope="service")
    async def on_ready(ctx: AgentLifecycleContext) -> None:
        seen.append((ctx.config, ctx.joined_room_ids))
        ran.set()

    @hook(EVENT_BOT_READY, scope="service")
    async def on_ready_after_reload(ctx: AgentLifecycleContext) -> None:
        seen.append((ctx.config, ("the reload's hooks",)))

    orchestrator.hook_registry_state.registry = HookRegistry.from_plugins([_hook_plugin("test-plugin", [on_ready])])

    async def hold_room_state() -> None:
        finalized.set()
        await publish_room_state.wait()

    async def reload_mid_apply() -> None:
        # The reload published its config and hooks and stopped the bot it replaces, whose successor has not started.
        orchestrator.config = reload_config
        orchestrator.hook_registry_state.registry = HookRegistry.from_plugins(
            [_hook_plugin("test-plugin", [on_ready_after_reload])],
        )
        general.client.rooms = {}
        mid_apply.set()
        await ran.wait()

    with (
        _matrix_free_startup(orchestrator),
        patch.object(orchestrator.config_reload, "after_reload", new=hold_room_state),
    ):
        runtime = asyncio.create_task(orchestrator.start())
        await asyncio.wait_for(finalized.wait(), SETTLE_TIMEOUT_SECONDS)
        assert not orchestrator.response_admission_gate.closed
        reload = asyncio.create_task(
            orchestrator.config_reload.apply_with_response_admission(
                reload_mid_apply,
                operation_name="test",
                request_is_current=lambda: True,
            ),
        )
        await asyncio.wait_for(mid_apply.wait(), SETTLE_TIMEOUT_SECONDS)
        publish_room_state.set()
        await asyncio.wait_for(reload, SETTLE_TIMEOUT_SECONDS)
        await orchestrator.stop()
        await asyncio.wait_for(runtime, SETTLE_TIMEOUT_SECONDS)

    assert seen == [(startup_config, ("!startup:localhost",))]


@pytest.mark.asyncio
async def test_stopped_bot_releases_startup_gate(tmp_path: Path) -> None:
    """A runtime whose only started bot stops before its first sync still gets ready."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    general = _startable_bot("general", synced=False)
    install_bots(orchestrator, {"general": general})

    def stop_instead_of_syncing(bots: list[AgentBot]) -> None:
        for bot in bots:
            bot.running = False

    with _matrix_free_startup(orchestrator), patch.object(orchestrator.fleet, "start_sync", stop_instead_of_syncing):
        await _run_orchestrator_start_until_ready(orchestrator)


@pytest.mark.asyncio
async def test_approval_recovery_ready_without_router(tmp_path: Path) -> None:
    """Startup approval recovery runs once runtime support is ready, in a runtime with no owner bot."""
    orchestrator = _MultiAgentOrchestrator(runtime_paths=TestAgentBot._runtime_paths(tmp_path), config=Config())
    install_bots(orchestrator, {"general": _startable_bot("general")})

    with _matrix_free_startup(orchestrator), _mock_approval_recovery(orchestrator) as recover_cards:
        await _run_orchestrator_start_until_ready(orchestrator, wait_for_startup_maintenance=True)

    recover_cards.assert_awaited_once_with()
