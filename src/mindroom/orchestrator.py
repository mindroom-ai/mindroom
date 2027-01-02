"""Multi-agent orchestration runtime."""

from __future__ import annotations

import asyncio
import signal
import time
from collections.abc import Awaitable, Callable
from contextlib import (
    AsyncExitStack,
    ExitStack,
    asynccontextmanager,
    contextmanager,
    suppress,
)
from contextvars import Context
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import batched
from typing import TYPE_CHECKING, Any, NoReturn, cast, overload
from uuid import uuid4

import uvicorn

from mindroom.agent_activity.approvals import record_approval_activity
from mindroom.agent_activity.recorder import AgentActivityRecorder
from mindroom.agent_cli.session import TurnToolRegistry
from mindroom.agent_reply_membership import AgentReplyMembershipIndex, RefreshOutcome
from mindroom.agent_reply_membership_sync import AgentReplyMembershipSync
from mindroom.api.api_socket_holder import borrow_listening_sockets
from mindroom.api.app_state import EmbeddedRuntime, ensure_app_state
from mindroom.api.startup_probes import serve_startup_probes
from mindroom.approval.card_actions import shutdown_approval_runtime
from mindroom.approval.hook_events import ApprovalHookEvents
from mindroom.approval.manager import approval_card_store, initialize_approval_store
from mindroom.approval.plugin_decisions import bind_tool_approval_decisions
from mindroom.approval.recovery import ApprovalRecovery
from mindroom.approval.transport import ApprovalMatrixTransport
from mindroom.attachments.storage import wait_for_attachment_cleanup_tasks
from mindroom.automations.builtins import resolve_automation_definition
from mindroom.automations.runner import AutomationRunner
from mindroom.background_tasks import (
    SupervisedLoop,
    create_background_task,
    run_blocking_until_complete,
    run_coroutine_until_complete,
    wait_for_background_tasks,
)
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.config.resolution import memory_plugin_selectors
from mindroom.config.runtime import validate_tool_registry
from mindroom.constants import ROUTER_AGENT_NAME, tracking_dir
from mindroom.desktop.identity import controller_identity_for_live_bot
from mindroom.desktop.share_publication import run_desktop_pairing_share_publication
from mindroom.egress_broker.env import egress_broker_enabled
from mindroom.embeddings.embedder_health import check_embedder_health, handle_embedder_config_reload
from mindroom.embeddings.health_state import publish_embedder_health_config
from mindroom.event_journal.approval_signals import DecidedCard
from mindroom.event_journal.identity import agent_of_principal, journal_principal_id
from mindroom.event_journal.legacy_ledger import import_all_legacy_ledger_files
from mindroom.event_loop_stall import (
    EventLoopStallDetector,
    shorten_gil_switch_interval,
    start_event_loop_stall_detector,
)
from mindroom.external_triggers.heartbeat import ExternalTriggerHeartbeatMonitor
from mindroom.file_locks import release_file_lock, try_exclusive_file_lock
from mindroom.heap_probe import freeze_startup_heap, start_heap_tasks
from mindroom.hooks.context import ConfigReloadedContext, HookBindings, service_hook_bindings
from mindroom.hooks.execution import emit, has_service_bot_ready_hooks, service_bot_ready_emission
from mindroom.hooks.registry import HookRegistry, HookRegistryLifetime, HookRegistryState
from mindroom.hooks.types import EVENT_CONFIG_RELOADED
from mindroom.integrations import bind_integrations, unbind_integrations
from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler, runtime_refresh_scheduler
from mindroom.knowledge.watch import KnowledgeSourceWatcher
from mindroom.knowledge_graph.runtime import KnowledgeGraphRuntime
from mindroom.listening.service import ListeningService
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.health import reset_matrix_sync_health
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.matrix.owner_devices import OwnerDevices
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.provisioning_heartbeat import run_provisioning_heartbeat
from mindroom.matrix.room_cleanup import cleanup_all_orphaned_bots
from mindroom.matrix.users import load_agent_user
from mindroom.matrix_rtc.call_manager import preload_matrix_call_dependencies
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import bind_mcp_server_manager
from mindroom.memory.auto_flush import MemoryAutoFlushService
from mindroom.memory.runtime import bind_memory, retire_memory
from mindroom.orchestration.startup_maintenance import StartupMaintenanceController
from mindroom.outbound_http.pool import runtime_http_pool
from mindroom.plugin_lifecycle import PluginLifespans
from mindroom.providers.model_http_client import aclose_model_http_client
from mindroom.response_activity import ActiveResponseIdentity
from mindroom.response_admission import ResponseAdmissionGate
from mindroom.runtime_shutdown import (
    CONFIG_RELOAD_SHUTDOWN,
    ORDERLY_SHUTDOWN,
    gather_shutdown_phase,
    run_process_shutdown_closers,
)
from mindroom.runtime_state import (
    clear_api_server_address,
    reset_runtime_state,
    set_api_server_address,
    set_runtime_failed,
    set_runtime_ready,
    set_runtime_starting,
)
from mindroom.scheduling.runtime import ScheduledTaskRuntime
from mindroom.skill_learning.runner import SkillReviewRunner
from mindroom.startup_errors import EventJournalLostError, MatrixSessionPoisonedError, PermanentStartupError
from mindroom.storage_format import check_storage_format, finalize_storage_format
from mindroom.token_counting.families import start_loading_o200k
from mindroom.tool_system.plugin_imports import PluginValidationError
from mindroom.tool_system.plugins import (
    ConfigPlugins,
    PluginGeneration,
    PluginReloadResult,
    config_plugins,
    dispose_plugins,
    prepare_plugins,
    publish_plugins,
    release_plugins,
    validate_memory_plugins,
)
from mindroom.tool_system.skills import clear_skill_cache, default_skill_roots, get_skill_snapshot
from mindroom.tool_system.tool_calls import aclose_tool_call_logs
from mindroom.turn_restrictions import DENY_ALL
from mindroom.turns.interactive_answers import bind_interactive_answers
from mindroom.workers.runtime import (
    begin_primary_worker_manager_shutdown,
    bind_worker_launch_config_source,
    lease_configured_primary_worker_manager,
    reset_primary_worker_manager,
    reset_worker_launch_config,
    shutdown_primary_worker_manager,
)

from . import file_watcher
from .bot import AgentBot, create_bot_for_entity
from .database_runtime import clear_pinned_database_settings, pin_database_settings
from .event_journal.opening import OpenEventJournal, bind_event_journal, open_event_journal
from .logging_config import get_logger, setup_logging
from .orchestration.accounts import prepare_managed_accounts, prepare_owner_account, validate_entity_accounts
from .orchestration.agent_state_migration import agent_state_prerequisites_error
from .orchestration.api_only import apply_api_only_config, require_offline_storage
from .orchestration.call_transcripts_runtime import CallTranscriptsRuntimeCoordinator
from .orchestration.computer_runtime import ComputerRuntimeCoordinator
from .orchestration.config_lifecycle import (
    ConfigReloadLifecycle,
    hold_published_config,
    load_published_config,
    load_startup_config,
)
from .orchestration.config_updates import (
    catalog_change_restarts,
    catalog_refresh_restarts,
    configured_entity_names,
    mcp_dependents,
)
from .orchestration.config_warnings import warn_about_config_risks
from .orchestration.entity_fleet import EntityFleet, EntityFleetHooks, EntityStartResults
from .orchestration.external_trigger_runtime import ExternalTriggerRuntimeCoordinator
from .orchestration.idle_compaction_runtime import IdleCompactionService
from .orchestration.plugin_http_runtime import bind_room_members, unbind_room_members
from .orchestration.plugin_watch import PluginReloadDeferredError, PluginWatchState, watch_plugins_task
from .orchestration.rooms import RoomSetup
from .orchestration.runtime import (
    cancel_logged_task,
    create_logged_task,
    is_permanent_startup_error,
    log_startup_phase_finished,
    log_startup_phase_started,
    matrix_sync_startup_timeout_seconds,
    run_shutdown_step,
    run_with_retry,
    wait_for_matrix_homeserver,
)
from .orchestration.script_checks import build_script_check_tick_runner
from .orchestration.script_runtime import (
    ScriptReloadBlockedError,
    ScriptRuntimeLifecycle,
    build_script_runtime,
    optional_script_gateway_url,
)
from .orchestration.services import sync_workspaces
from .orchestration.storage_preparation import prepare_configured_storage, prepare_runtime_storage
from .orchestration.thread_auto_reopen_runtime import ThreadAutoReopenCoordinator
from .orchestration.thread_snooze_runtime import ThreadSnoozeRuntimeCoordinator
from .orchestration.todo_poke_runtime import TodoPokeRuntimeCoordinator
from .orchestration.tool_job_runtime import ToolJobRuntimeCoordinator
from .orchestration.turn_recovery import TurnJournalRecovery
from .orchestration.workflow_runtime import WorkflowRuntimeLifecycle, build_workflow_runtime
from .reactive_triggers.service import ReactiveTriggerService
from .reminders.runtime import ReminderRuntimeService
from .reminders.store import ReminderStore
from .room_steward import http_room_steward, membership_observers, room_poster, room_steward
from .steward_duties import reconcile_held_room_states, runs_room_hooks
from .thread_export.workspace_sync import WorkspaceThreadExportDeps, WorkspaceThreadExportRunner

if TYPE_CHECKING:
    import socket
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager, AbstractContextManager
    from pathlib import Path
    from types import FrameType

    import nio

    from mindroom.desktop.identity import DesktopControllerIdentity
    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.event_journal.approval_signals import EndedApproval, ShownCard
    from mindroom.event_journal.store import EventJournalStore
    from mindroom.event_journal.views import ApprovalDeliveryView
    from mindroom.matrix.users import AgentMatrixUser
    from mindroom.storage_format import VolumeFormatStatus
    from mindroom.tool_jobs.execution_authority import JobCall
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

    from .config.main import Config
    from .constants import RuntimePaths
    from .orchestration.config_updates import ConfigUpdatePlan
    from .orchestration.services import RuntimeBinder, RuntimeService
    from .workflow_runs.engine import WorkflowEngine

__all__ = ["main"]

logger = get_logger(__name__)


_MATRIX_HTTP_DRAIN_SECONDS = 5.0
# Leave time for lifespan shutdown after the concurrent HTTP drains.
_EMBEDDED_API_SHUTDOWN_GRACE_SECONDS = _MATRIX_HTTP_DRAIN_SECONDS + 5.0
_EVENT_JOURNAL_CHECK_SECONDS = 30.0
_FIRST_SYNC_POLL_SECONDS = 0.05


type _PluginWatchCapture = tuple[tuple[Path, ...], dict[Path, dict[Path, int]]]


async def _send_reminder_message(
    client: nio.AsyncClient,
    room_id: str,
    content: dict[str, Any],
    transaction_id: str,
) -> bool:
    result = await send_message_result(
        client,
        room_id,
        content,
        provenance=TurnOutput(DENY_ALL),
        operation="reminder_delivery",
        transaction_id=transaction_id,
    )
    return result is not None


@dataclass(frozen=True)
class _StagedPlugins:
    """Candidate plugins and pre-load watcher baselines.

    With ``watch=None``, a selector-only copy shares installed code that must not be disposed on unwind.
    """

    generation: PluginGeneration
    watch: _PluginWatchCapture | None


@dataclass(frozen=True)
class _EmbeddedApiServerContext:
    """Shared identity fields for embedded API server lifecycle logs."""

    host: str
    port: int

    def log_context(self) -> dict[str, object]:
        """Return structured fields common to API server lifecycle logs."""
        return {"host": self.host, "port": self.port}


def _signal_name(sig: int) -> str:
    """Return a stable signal name for lifecycle logs."""
    for candidate in signal.Signals:
        if candidate.value == sig:
            return candidate.name
    return str(sig)


def _raise_embedded_api_server_exit(
    api_server: _EmbeddedApiServerContext,
    *,
    reason: str,
    cause: BaseException | None = None,
) -> NoReturn:
    """Raise the fatal lifecycle error for an unexpected API server exit, which `_run_runtime` logs."""
    msg = f"Embedded API server on {api_server.host}:{api_server.port} exited unexpectedly: {reason}"
    raise RuntimeError(msg) from cause


class _SignalAwareUvicornServer(uvicorn.Server):
    """Uvicorn server that sets the shared shutdown event on a signal and stops whenever that event is set."""

    def __init__(
        self,
        config: uvicorn.Config,
        shutdown_requested: asyncio.Event,
        *,
        on_started: Callable[[str, int], Awaitable[None]] | None = None,
        on_stopping: Callable[[asyncio.Event], Coroutine[object, object, None]] | None = None,
    ) -> None:
        super().__init__(config)
        self._shutdown_requested = shutdown_requested
        self._force_exit_requested = asyncio.Event()
        self._on_started = on_started
        self._on_stopping = on_stopping
        self.received_signal_name: str | None = None

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        """Publish the API address only after Uvicorn successfully binds it."""
        await super().startup(sockets=sockets)
        if not self.started:
            return
        listeners = self.servers[0].sockets
        assert listeners is not None
        bound_address = cast("tuple[str, int] | tuple[str, int, int, int]", listeners[0].getsockname())
        bound_host, bound_port = bound_address[:2]
        set_api_server_address(bound_host, bound_port)
        if self._on_started is not None:
            await self._on_started(bound_host, bound_port)
        logger.info("embedded_api_server_started", host=bound_host, port=bound_port)

    async def _wait_tasks_to_complete(self) -> None:
        # Uvicorn has already fenced the listeners and accepted connections.
        # Wait for both carriers here, before it shuts down the shared app lifespan.
        async with asyncio.TaskGroup() as drains:
            if self._on_stopping is not None:
                drains.create_task(self._on_stopping(self._force_exit_requested))
            await super()._wait_tasks_to_complete()

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        """Surface a signal as the runtime's shutdown request; a SIGINT during shutdown forces exit, as in Uvicorn."""
        del frame
        signal_number = int(sig)
        if self._shutdown_requested.is_set() and signal_number == int(signal.SIGINT):
            self.force_exit = True
            self._force_exit_requested.set()
        # A signal handler can interrupt a log write, which is not reentrant, so it
        # only records the signal; the serve loop's exit log reports it.
        self.received_signal_name = _signal_name(signal_number)
        self._shutdown_requested.set()

    async def on_tick(self, counter: int) -> bool:
        """End the main loop once the runtime requests shutdown, always through Uvicorn's shutdown.

        Older supported Uvicorn versions skip lifespan shutdown if `should_exit` is already set as startup ends.
        """
        return self._shutdown_requested.is_set() or await super().on_tick(counter)

    async def watch_api_socket_holder(self, lease: socket.socket) -> None:
        """Stop serving and release the listening sockets if their holder disappears."""
        with suppress(OSError):
            lease.setblocking(False)
            await asyncio.get_running_loop().sock_recv(lease, 1)
        if not self._shutdown_requested.is_set():
            logger.warning("api_socket_holder_disconnected", host=self.config.host, port=self.config.port)
            self.should_exit = True


@dataclass
class _MultiAgentOrchestrator:
    """Orchestrates multiple agent bots."""

    runtime_paths: RuntimePaths
    # The config startup loaded, then each one a reload publishes; every bot reads it here.
    config: Config
    api_enabled: bool = True
    matrix_http_target: MatrixHttpTarget | None = field(default=None, init=False, repr=False)
    on_session_poisoned: Callable[[str], None] | None = None
    shutdown_requested: asyncio.Event | None = field(default=None, repr=False)
    no_matrix: bool = False
    fleet: EntityFleet = field(init=False)
    scheduled_tasks: ScheduledTaskRuntime = field(init=False)
    thread_snooze: ThreadSnoozeRuntimeCoordinator = field(init=False)
    thread_auto_reopen: ThreadAutoReopenCoordinator = field(init=False)
    reactive_triggers: ReactiveTriggerService = field(init=False)
    # The one journal every bot in this process borrows a store from, opened on
    # first use and closed after the last bot stops.
    _open_journal: OpenEventJournal | None = field(default=None, init=False, repr=False)
    _activity: AgentActivityRecorder | None = field(default=None, init=False, repr=False)
    _stop_activity_signals: tuple[Callable[[], None], ...] = field(default=(), init=False, repr=False)
    _journal_held: bool = field(default=False, init=False, repr=False)
    running: bool = field(default=False, init=False)
    _idle_compaction: IdleCompactionService = field(init=False, repr=False)
    _memory_auto_flush: MemoryAutoFlushService = field(init=False, repr=False)
    _listening: ListeningService = field(init=False, repr=False)
    _reminders: ReminderRuntimeService = field(init=False, repr=False)
    # Services whose lifecycle follows the active config, in start order; they stop in reverse.
    _services: tuple[RuntimeService, ...] = field(init=False, repr=False)
    _skill_reviews: SkillReviewRunner = field(init=False, repr=False)
    _automations: AutomationRunner = field(init=False, repr=False)
    _budgets: BudgetMonitor = field(init=False, repr=False)
    _todo_poke_runtime: TodoPokeRuntimeCoordinator = field(init=False, repr=False)
    _knowledge_graph: KnowledgeGraphRuntime = field(init=False, repr=False)
    _tool_job_runtime: ToolJobRuntimeCoordinator = field(init=False, repr=False)
    _thread_export_runner: WorkspaceThreadExportRunner = field(init=False, repr=False)
    config_reload: ConfigReloadLifecycle = field(init=False)
    _incoming_reload_config: Config | None = field(default=None, init=False, repr=False)
    _mcp_manager: MCPServerManager | None = field(default=None, init=False)
    _config_update_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _agent_keys_edit_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)
    turn_recovery: TurnJournalRecovery = field(init=False, repr=False)
    response_admission_gate: ResponseAdmissionGate = field(default_factory=ResponseAdmissionGate, init=False)
    _mcp_catalog_change_task_owner: object = field(default_factory=object, init=False, repr=False)
    _pending_mcp_catalog_restarts: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False, repr=False)
    plugin_watch: PluginWatchState = field(init=False)
    _plugin_generation: PluginGeneration | None = field(default=None, init=False, repr=False)
    _plugin_lifespans: PluginLifespans = field(init=False, repr=False)
    agent_cli_registry: TurnToolRegistry = field(default_factory=TurnToolRegistry, init=False)
    _knowledge_refresh_scheduler: KnowledgeRefreshScheduler = field(init=False)
    _knowledge_source_watcher: KnowledgeSourceWatcher = field(init=False)
    # The one holder of the active hook registry; the runtime, the scheduled-task runtime, and each bot generation
    # read it through a lifetime of their own that ends when they stop.
    hook_registry_state: HookRegistryState = field(
        default_factory=lambda: HookRegistryState(HookRegistry.empty()),
        init=False,
        repr=False,
    )
    _hook_lifetime: HookRegistryLifetime = field(init=False, repr=False)
    _stopping: bool = field(default=False, init=False, repr=False)
    _runtime_shutdown_event: asyncio.Event | None = field(default=None, init=False, repr=False)
    _runtime_ready_event: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _desktop_shares_changed: asyncio.Event = field(default_factory=asyncio.Event, init=False, repr=False)
    _computer_runtime: ComputerRuntimeCoordinator = field(init=False, repr=False)
    _external_trigger_runtime: ExternalTriggerRuntimeCoordinator = field(init=False, repr=False)
    _external_trigger_heartbeat: ExternalTriggerHeartbeatMonitor = field(init=False, repr=False)
    _call_transcripts_runtime: CallTranscriptsRuntimeCoordinator = field(init=False, repr=False)
    _runtime_binders: tuple[RuntimeBinder, ...] = field(init=False, repr=False)
    _approval_transport: ApprovalMatrixTransport = field(init=False, repr=False)
    _startup_maintenance: StartupMaintenanceController = field(init=False, repr=False)
    _rooms: RoomSetup = field(init=False, repr=False)
    _script_runtime: ScriptRuntimeLifecycle = field(init=False, repr=False)
    _workflow_runtime: WorkflowRuntimeLifecycle = field(init=False, repr=False)
    agent_reply_memberships: AgentReplyMembershipIndex = field(
        default_factory=AgentReplyMembershipIndex,
        init=False,
        repr=False,
    )
    agent_reply_membership_sync: AgentReplyMembershipSync = field(init=False, repr=False)

    _owner_devices: OwnerDevices = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Build the runtime's collaborators around its paths and published config."""
        self._owner_devices = OwnerDevices(self.runtime_paths)
        self.hook_registry_state.room_hook_owner = partial(runs_room_hooks, self)
        self._hook_lifetime = self.hook_registry_state.lifetime()
        self.fleet = EntityFleet(
            EntityFleetHooks(
                create_bots=self._create_bots,
                before_start=self._prepare_owner_account,
                start_blocked=self._entities_blocked_by_failed_mcp_servers,
                entities_changing=self._entities_changing,
                entities_started=self._entities_started,
                setup_rooms_after_retry=self._setup_rooms_after_retry,
                reconcile_removed=self._reconcile_removed_entities,
                end_replies=self._end_entity_replies,
                on_session_poisoned=self._handle_session_poisoned,
            ),
        )
        self.scheduled_tasks = ScheduledTaskRuntime(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bots=lambda: self.agent_bots,
            hooks=self.hook_registry_state.lifetime(),
            event_journal=self.event_journal_store,
        )
        self.thread_snooze = ThreadSnoozeRuntimeCoordinator(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bots=lambda: self.agent_bots,
        )
        self.thread_auto_reopen = ThreadAutoReopenCoordinator(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bots=lambda: self.agent_bots,
        )
        self.reactive_triggers = ReactiveTriggerService(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bots=lambda: self.agent_bots,
            memberships=self.agent_reply_memberships,
            hook_bindings=self.service_hook_bindings,
        )
        self._knowledge_refresh_scheduler = runtime_refresh_scheduler(self.runtime_paths)
        self._knowledge_refresh_scheduler.config_provider = lambda: self.config
        self._knowledge_refresh_scheduler.policy_config_provider = self.effective_policy_config
        self._knowledge_source_watcher = KnowledgeSourceWatcher(self._knowledge_refresh_scheduler, self.runtime_paths)
        self.agent_reply_membership_sync = AgentReplyMembershipSync(
            self.agent_reply_memberships,
            lambda: self.agent_bots.values(),
        )
        self.plugin_watch = PluginWatchState(runtime_paths=self.runtime_paths)
        self._plugin_lifespans = PluginLifespans(
            self.runtime_paths,
            lambda: self.config,
            event_sources=self.reactive_triggers.event_sources,
        )
        self.turn_recovery = TurnJournalRecovery(
            config=lambda: self.config,
            bots=lambda: self.agent_bots,
            first_sync_complete=self.entity_first_sync_complete,
            runtime_ready=self._runtime_ready_event.is_set,
        )
        self._computer_runtime = ComputerRuntimeCoordinator(
            runtime_paths=self.runtime_paths,
            api_enabled=self.api_enabled,
            agent_reply_memberships=self.agent_reply_memberships,
            refresh_agent_reply_memberships_when_needed=self.refresh_agent_reply_memberships_when_needed,
        )
        self._external_trigger_runtime = ExternalTriggerRuntimeCoordinator(
            api_enabled=self.api_enabled,
            on_reactive_event=self.reactive_triggers.notify_work,
        )
        self._external_trigger_heartbeat = ExternalTriggerHeartbeatMonitor(
            runtime_paths=self.runtime_paths,
            api_enabled=self.api_enabled,
            config_provider=lambda: self.config,
            bots=lambda: self.agent_bots,
            memberships=self.agent_reply_memberships,
        )
        self._call_transcripts_runtime = CallTranscriptsRuntimeCoordinator(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bots=lambda: self.agent_bots,
            entity_is_disabled=self.fleet.is_disabled,
            shutdown_pending=self._shutdown_pending,
        )
        self._runtime_binders = (
            self._external_trigger_runtime,
            self._computer_runtime,
            self._call_transcripts_runtime,
        )
        self._skill_reviews = SkillReviewRunner(
            self.runtime_paths,
            lambda agent_name: self.agent_bots.get(agent_name),
            logging_config_provider=lambda: self.config,
        )
        self._automations = AutomationRunner(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bot_provider=lambda entity_name: self.agent_bots.get(entity_name),
            definition_provider=lambda name: resolve_automation_definition(name, self.hook_registry.automations),
            agent_reply_memberships=self.agent_reply_memberships,
        )
        self._budgets = BudgetMonitor(runtime_paths=self.runtime_paths, config_provider=lambda: self.config)
        self._knowledge_graph = KnowledgeGraphRuntime(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            redacted_event_ids=self.redacted_event_ids,
        )
        self._todo_poke_runtime = TodoPokeRuntimeCoordinator(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bot_provider=lambda entity_name: self.agent_bots.get(entity_name),
            agent_reply_memberships=self.agent_reply_memberships,
        )
        self._tool_job_runtime = ToolJobRuntimeCoordinator(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bot_provider=lambda entity_name: self.agent_bots.get(entity_name),
            agent_reply_memberships=self.agent_reply_memberships,
            journal_provider=self.event_journal_store,
            entity_unavailable=self.fleet.is_disabled,
            workflow_engine=lambda: self._workflow_runtime.engine,
            stable_config_snapshots=True,
        )
        self._thread_export_runner = WorkspaceThreadExportRunner(
            WorkspaceThreadExportDeps(
                runtime_paths=self.runtime_paths,
                config_provider=lambda: self.config,
                bot_provider=lambda entity_name: self.agent_bots.get(entity_name),
                steward_provider=self.room_steward,
                response_admission_gate=self.response_admission_gate,
                agent_reply_memberships=self.agent_reply_memberships,
            ),
        )
        self._memory_auto_flush = MemoryAutoFlushService(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            redacted_event_ids=self.redacted_event_ids,
        )
        self._idle_compaction = IdleCompactionService(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            bot_provider=lambda entity_name: self.agent_bots.get(entity_name),
            budget_monitor=self._budgets,
        )
        self._listening = ListeningService(
            self.runtime_paths,
            lambda: self.config,
            lambda: self.agent_bots,
            self.agent_reply_memberships,
        )
        self._reminders = ReminderRuntimeService(
            ReminderStore(self.runtime_paths),
            lambda: self.agent_bots,
            _send_reminder_message,
        )
        self._services = (
            self._memory_auto_flush,
            self._listening,
            self._knowledge_source_watcher,
            self._knowledge_graph,
            self._todo_poke_runtime,
            self.thread_snooze,
            self.thread_auto_reopen,
            self._reminders,
            self.reactive_triggers,
            self._external_trigger_heartbeat,
            self._automations,
            self._budgets,
            self._thread_export_runner,
            self._idle_compaction,
        )
        if self.no_matrix:
            self._services = (self._knowledge_source_watcher, self._knowledge_graph, self._budgets)
        self._script_runtime = build_script_runtime(
            self.runtime_paths,
            config_provider=lambda: self.config,
            bot_provider=lambda agent_name: self.agent_bots.get(agent_name),
            worker_lease_provider=lambda required_backend_locator: lease_configured_primary_worker_manager(
                self.runtime_paths,
                required_backend_locator=required_backend_locator,
            ),
            api_enabled=self.api_enabled,
        )
        self.reactive_triggers.set_script_check_runner(
            build_script_check_tick_runner(
                runtime_paths=self.runtime_paths,
                bots=lambda: self.agent_bots,
                memberships=self.agent_reply_memberships,
                manager_provider=lambda: self._script_runtime.tool_manager,
                broker=self._script_runtime.broker,
            ),
        )
        self._workflow_runtime = build_workflow_runtime(
            self._script_runtime,
            journal_provider=self.event_journal_store,
            reply_open=self._reply_delivery_open,
        )
        self._rooms = RoomSetup(
            runtime_paths=self.runtime_paths,
            config_provider=lambda: self.config,
            owner_client=lambda: self.running_entity_client(ROUTER_AGENT_NAME),
            refresh_agent_reply_memberships=lambda: self.refresh_agent_reply_memberships(),
            reconcile_room_states=lambda: reconcile_held_room_states(self),
            publication_allowed=lambda: not self.response_admission_gate.closed,
            excluded_unmanaged_room_ids=self._reminders.dm_room_ids,
            on_root_space_ready=self._personal_room_root_space_ready,
        )
        self.config_reload = ConfigReloadLifecycle(
            runtime_paths=self.runtime_paths,
            is_running=lambda: self.running,
            current_config=lambda: self.config,
            agent_bots=lambda: self.agent_bots,
            load_config=partial(
                load_published_config,
                self.runtime_paths,
                api_enabled=self.api_enabled,
                shutdown_pending=lambda: self.config_reload.shutting_down,
                validate=lambda config: self.config_reload.validate_matrix_sync_mode(config),
            ),
            shutdown_pending=self._shutdown_pending,
            apply_update_plan=self._apply_api_only_update_plan if self.no_matrix else self._apply_config_update_plan,
            response_admission_gate=self.response_admission_gate,
            before_runtime_replacement=self._thread_export_runner.prepare_runtime_replacement,
            rebind_published_config_consumers=lambda: self._bind_trigger_runtimes(),
            finish_reload=self._script_runtime.finish_reload,
            after_reload=self._after_config_reload,
            config_update_lock=self._config_update_lock,
            startup_sync_mode=None if self.no_matrix else self.config.matrix_sync.mode,
        )
        self._approval_hook_events = ApprovalHookEvents(self)
        self._approval_transport = ApprovalMatrixTransport(
            bots=lambda: self.agent_bots,
            room_poster=self.room_poster,
            cards=self._approval_cards,
        )
        self._approval_recovery = ApprovalRecovery(
            deliver_unavailable_notice=self._approval_transport.deliver_unavailable_notice,
            journal_provider=self.event_journal_store,
            entity_configured=lambda name: name in self.config.agents or name in self.config.teams,
            owner_absent=lambda: not self.config.needs_owner_account(),
            entity_permanently_unavailable=self.fleet.is_disabled,
            recover_unavailable_final=self._recover_unavailable_final,
        )
        self._startup_maintenance = StartupMaintenanceController(
            setup_rooms_and_memberships=self._setup_startup_rooms_and_memberships,
            sync_runtime_support=lambda config: self._sync_runtime_support_services(config),
            mark_runtime_support_ready=lambda: self._approval_recovery.mark_startup_runtime_support_ready(),
            new_first_sync_deadline=self._first_sync_deadline,
            cleanup_orphaned_bots=self._cleanup_orphaned_bots,
            wait_for_first_syncs=self._wait_for_bots_first_sync,
            sync_script_checks=lambda config: self.reactive_triggers.sync_script_checks(config),
        )

    @property
    def agent_bots(self) -> Mapping[str, AgentBot]:
        """Return every managed bot by entity name; the fleet owns their lifecycle."""
        return self.fleet.bots

    @property
    def hook_registry(self) -> HookRegistry:
        """Return the active hook registry for the runtime's own hooks, which hold none once it stops."""
        return self._hook_lifetime.registry

    @property
    def script_runtime(self) -> ScriptRuntimeLifecycle:
        """Return the process-local background-script lifecycle collaborator."""
        return self._script_runtime

    @property
    def workflow_engine(self) -> WorkflowEngine:
        """Return the process-local workflow engine."""
        return self._workflow_runtime.engine

    def active_call_identities(self) -> list[ActiveResponseIdentity]:
        """Return one identity per voice call that any bot has joined or is joining."""
        return [
            ActiveResponseIdentity(responder=entity_name, requester_id=requester_id)
            for entity_name, bot in self.agent_bots.items()
            for requester_id in bot.active_call_requesters
        ]

    @property
    def knowledge_refresh_scheduler(self) -> KnowledgeRefreshScheduler:
        """Return the orchestrator-owned background knowledge refresh scheduler."""
        return self._knowledge_refresh_scheduler

    @property
    def skill_reviews(self) -> SkillReviewRunner:
        """Return the orchestrator-owned runner of automatic skill reviews."""
        return self._skill_reviews

    @property
    def automations(self) -> AutomationRunner:
        """Return the orchestrator-owned runner of automations."""
        return self._automations

    @property
    def budgets(self) -> BudgetMonitor:
        """Return the orchestrator-owned monitor of per-user spending budgets."""
        return self._budgets

    @property
    def reminders(self) -> ReminderRuntimeService:
        """Return the orchestrator-owned reminder scheduler."""
        return self._reminders

    def running_entity_names(self) -> frozenset[str]:
        """Return the entities whose current bot generation is running."""
        return frozenset(entity_name for entity_name, bot in self.agent_bots.items() if bot.running)

    def entity_first_sync_complete(self, entity_name: str) -> bool | None:
        """Return first-sync readiness for the current entity generation."""
        bot = self.agent_bots.get(entity_name)
        if bot is None:
            return None
        return bot.running and bot.first_sync_complete

    def applied_config(self) -> Config:
        """Return the last fully applied policy, or the startup policy before initial publication."""
        return self.config_reload.fully_applied_config or self.config

    def desktop_controller_identity(self, entity_name: str) -> DesktopControllerIdentity:
        """Resolve the current running bot's already-owned Matrix device pin."""
        return controller_identity_for_live_bot(
            entity_name,
            self.agent_bots.get(entity_name),
        )

    def _reset_runtime_shutdown_event(self) -> asyncio.Event:
        """Create the shutdown event for the current orchestrator run."""
        shutdown_event = asyncio.Event()
        self._runtime_shutdown_event = shutdown_event
        return shutdown_event

    async def send_approval_notice(
        self,
        *,
        room_id: str,
        approval_event_id: str,
        thread_id: str | None,
        reason: str,
    ) -> bool:
        """Send one approval notice through the public runtime protocol."""
        return await self._approval_transport.send_notice(
            room_id=room_id,
            approval_event_id=approval_event_id,
            thread_id=thread_id,
            reason=reason,
        )

    async def _recover_unavailable_final(
        self,
        principal_id: str,
        continuation: ApprovalContinuation,
    ) -> bool:
        """Finalize frozen success as its original Matrix principal, without model startup."""
        bot = self.agent_bots.get(continuation.entity_name)
        if bot is not None and bot.journal_principal().principal_id != principal_id:
            bot = None
        if bot is None:
            agent_user = load_agent_user(continuation.entity_name, self.runtime_paths)
            if agent_user is None:
                logger.error(
                    "approval_original_principal_account_missing",
                    approval_id=continuation.approval_id,
                    entity_name=continuation.entity_name,
                    principal_id=principal_id,
                )
                return False
            # Built like any managed bot, but with no rooms: the entity may no longer be configured.
            bot = AgentBot(agent_user, rooms=[], orchestrator=self)
            if bot.journal_principal().principal_id != principal_id:
                logger.error(
                    "approval_original_principal_identity_mismatch",
                    approval_id=continuation.approval_id,
                    expected_principal_id=principal_id,
                    actual_principal_id=bot.journal_principal().principal_id,
                )
                return False

        return await bot.recover_approval_final(continuation.approval_id)

    async def leave_matrix_room(self, agent_name: str, room_id: str) -> bool:
        """Route dashboard departures through the current bot's durable membership owner."""
        if not self.response_admission_gate.admit():
            msg = "MindRoom is starting or reloading; retry the room departure"
            raise RuntimeError(msg)
        try:
            bot = self.agent_bots.get(agent_name)
            if bot is None or not bot.running or bot.client is None:
                msg = f"No running Matrix owner for {agent_name}"
                raise RuntimeError(msg)
            return await bot.change_local_membership(room_id, "leave")
        finally:
            self.response_admission_gate.release()

    def _approval_cards(self) -> ApprovalDeliveryView:
        """Return the one principal that keeps every approval's books, whichever account sends a card."""
        return approval_card_store(self.event_journal_store, self.runtime_paths)

    def _bind_started_runtime_support_services(self) -> None:
        """Bind current runtime support objects needed by live callbacks."""
        self._configure_approval_store_transport()
        self._thread_export_runner.queue_full_pass()

    async def _start_runtime_support(self) -> None:
        """Bind live-callback support, then start the job and script runtimes that deliver through the started bots."""
        await self._owner_devices.sync(self.config)
        self._bind_started_runtime_support_services()
        await self._tool_job_runtime.sync()
        await self._script_runtime.start()
        await self._workflow_runtime.start()
        await self._knowledge_source_watcher.schedule_chroma_migrations(self.config)

    async def _setup_startup_rooms_and_memberships(self, bots: list[AgentBot]) -> None:
        """Run startup room setup, then publish trigger delivery runtime."""
        await self._set_up_rooms_then_bind(bots, retry_step="Setting up Matrix rooms and memberships")
        self._bind_integrations()

    async def _set_up_rooms_then_bind(self, bots: list[AgentBot], *, retry_step: str | None = None) -> None:
        """Reconcile the rooms of bots that just started, then bind trigger delivery to whatever now runs.

        With ``retry_step`` the setup retries until it succeeds, which suits work nothing waits on; without it, a
        failure propagates to the caller holding the config-update lock. A failure still binds first, so a
        replacement whose setup failed does not leave delivery unbound; cancellation does not, so a shutdown's
        withdrawal stands.
        """
        try:
            if bots and retry_step is not None:
                await run_with_retry(
                    retry_step,
                    partial(self._rooms.setup, bots),
                    permanent_error_check=is_permanent_startup_error,
                    update_runtime_state=False,
                )
            elif bots:
                await self._rooms.setup(bots)
        except Exception:
            self._bind_trigger_runtimes()
            raise
        self._bind_trigger_runtimes()

    def _bind_integrations(self) -> None:
        """Let integration events reach the live agent bots; `self.agent_bots` stays current, so one binding lasts."""
        if not self.running or not self.api_enabled:
            return
        from mindroom.api import main as api_main  # noqa: PLC0415

        bind_integrations(api_main.app, self.agent_bots, self.agent_reply_memberships, self.reactive_triggers)

    def _unbind_integrations(self) -> list[tuple[str, object]]:
        """Refuse new integration events and return each unbound runtime by name, which owns its running deliveries."""
        if not self.api_enabled:
            return []
        from mindroom.api import main as api_main  # noqa: PLC0415

        return unbind_integrations(api_main.app)

    def _configure_approval_store_transport(self) -> None:
        """Bind approval transport hooks to the current shared runtime services."""
        cards = self._approval_cards()
        initialize_approval_store(
            self.runtime_paths,
            transport=self._approval_transport,
            cards=cards,
            recovery=self._approval_recovery,
            config_getter=lambda: self.config,
        )
        if not self._stopping:
            self._approval_hook_events.follow(cards.approvals.signals)

    def _running_bots_for_entities(self, entity_names: Iterable[str]) -> list[AgentBot]:
        """Return running bots for the given entity names."""
        running_bots: list[AgentBot] = []
        for entity_name in entity_names:
            bot = self.agent_bots.get(entity_name)
            if bot is not None and bot.running:
                running_bots.append(bot)
        return running_bots

    async def _sync_runtime_support_services(self, config: Config, *, previous_config: Config | None = None) -> None:
        """Bring every runtime service in line with the active config."""
        await sync_workspaces(config, self.runtime_paths, previous_config)
        self._configure_approval_store_transport()
        for service in self._services:
            if service is self.reactive_triggers:
                if not self._runtime_ready_event.is_set():
                    # A reload during the initial first-sync wait must not start reactive work before publication.
                    continue
                if self._startup_maintenance.replay_pending and config.triggers.is_reactive_active:
                    # Replay starts polling after the first-sync wait, and delivery after room setup.
                    if not config.triggers.script_check_enabled:
                        await self.reactive_triggers.stop_script_checks()
                    continue
            await service.sync(config)
        await self._tool_job_runtime.sync()

    async def _stop_mcp_manager(self) -> None:
        """Stop the MCP manager and clear the active runtime binding."""
        manager = self._mcp_manager
        self._mcp_manager = None
        bind_mcp_server_manager(None)
        if manager is not None:
            await manager.shutdown()

    async def _sync_mcp_manager(self, config: Config) -> set[str]:
        """Create or refresh the orchestrator-owned MCP manager."""
        manager = self._mcp_manager
        if manager is None:
            manager = MCPServerManager(
                self.runtime_paths,
                on_catalog_change=self._notify_mcp_catalog_change,
            )
            self._mcp_manager = manager
        bind_mcp_server_manager(manager)
        return await manager.sync_servers(config)

    def _entities_blocked_by_failed_mcp_servers(self, entity_names: set[str]) -> set[str]:
        """Return entities blocked because a required MCP server is currently unavailable."""
        manager = self._mcp_manager
        if manager is None:
            return set()
        failed_server_ids = manager.failed_required_server_ids()
        if not failed_server_ids:
            return set()
        return mcp_dependents(self.config, failed_server_ids) & entity_names

    def _log_mcp_degraded_entities(self, config: Config) -> None:
        """Warn once per unavailable optional MCP server about entities running without its tools."""
        manager = self._mcp_manager
        if manager is None:
            return
        running_entities = self.running_entity_names()
        for server_id in sorted(manager.failed_server_ids() - manager.failed_required_server_ids()):
            degraded_entities = mcp_dependents(config, {server_id}) & running_entities
            if not degraded_entities:
                continue
            logger.warning(
                "Entities running without tools from unavailable MCP server",
                server_id=server_id,
                degraded_entities=sorted(degraded_entities),
            )

    def validate_managed_entity_identities(self) -> None:
        """Validate persisted managed Matrix identities for the live config."""
        validate_entity_accounts(self.config, self.runtime_paths)

    def _create_managed_bot(self, entity_name: str, user: AgentMatrixUser) -> AgentBot:
        bot = create_bot_for_entity(
            entity_name,
            user,
            self,
            on_response_finished=partial(self._idle_compaction.note_turn_finished, entity_name),
        )
        if self._shutdown_pending():
            bot.begin_call_shutdown()
        return bot

    async def _create_bots(self, entity_names: set[str]) -> dict[str, AgentBot]:
        """Prepare Matrix accounts, then build bots for entities the published config configures."""
        entity_users = await prepare_managed_accounts(
            self.config,
            self.runtime_paths,
            sorted(entity_names),
            include_internal_user=False,
            update_runtime_state=not self.running,
        )
        return {
            entity_name: self._create_managed_bot(entity_name, entity_users[entity_name])
            for entity_name in sorted(entity_names)
        }

    async def _prepare_owner_account(self, bot: AgentBot) -> AgentBot:
        """Build the optional owner's bot from the account its start prepares, so its failure blocks no agent's start."""
        if bot.agent_name != ROUTER_AGENT_NAME or (bot.agent_user.password or bot.agent_user.access_token) is not None:
            return bot
        user = await prepare_owner_account(self.config, self.runtime_paths)
        return self._create_managed_bot(ROUTER_AGENT_NAME, user)

    def observe_room_activity(self, room_id: str) -> None:
        """Let thread exports know that a bot admitted a conversation event in one room."""
        self._thread_export_runner.mark_room_activity(room_id)

    def _handle_session_poisoned(self, bot: AgentBot) -> None:
        """Report poisoning only for a bot still owned by the live runtime."""
        if not self.running or self.fleet.bots.get(bot.agent_name) is not bot:
            return
        if self.on_session_poisoned is not None:
            self.on_session_poisoned(bot.agent_name)

    async def _entities_changing(self, entity_names: set[str]) -> None:
        """Withdraw capabilities bound to these entities before any of them stops."""
        for binder in self._runtime_binders:
            binder.unbind()
        await self.scheduled_tasks.release(entity_names)

    async def _reconcile_removed_entities(self, entity_names: set[str]) -> set[str]:
        """Settle removed entities' approvals and scheduled tasks while their bots exist; return unresolved approvals."""
        await self.scheduled_tasks.fail_removed(entity_names)
        return await self._approval_recovery.reconcile_removed_entities(entity_names)

    async def _entities_started(self, results: EntityStartResults) -> None:
        """Publish one batch of start outcomes to the runtime services that depend on live bots."""
        self._bind_started_runtime_support_services()
        await self._approval_recovery.reconcile_unavailable_entities(results.permanently_failed_entities)
        self.turn_recovery.schedule()

    async def _cleanup_orphaned_bots(self, config: Config) -> None:
        """Remove retired bot identities from rooms using the running owner account."""
        owner_client = self.running_entity_client(ROUTER_AGENT_NAME)
        if owner_client is None:
            return
        try:
            await cleanup_all_orphaned_bots(owner_client, config, self.runtime_paths)
        except Exception as error:
            logger.warning("orphaned_bot_cleanup_failed", error=str(error))

    async def _setup_rooms_after_retry(self, entity_name: str) -> None:
        """Reconcile rooms after a background retry started one entity, and every bot's rooms after the owner started."""
        if self._startup_maintenance.replay_pending:
            # A replacement can cancel this retry while it waits for the apply lock.
            async with self._config_update_lock:
                if self._startup_maintenance.resume_pending(
                    self._startup_maintenance_config(),
                    lambda: self._running_bots_for_entities(self.agent_bots),
                ):
                    return
        if entity_name == ROUTER_AGENT_NAME:
            await self._cleanup_orphaned_bots(self.config)
        bots_to_setup = self._running_bots_for_entities(
            self.agent_bots if entity_name == ROUTER_AGENT_NAME else (entity_name,),
        )
        await self._set_up_rooms_then_bind(
            bots_to_setup,
            retry_step=f"Updating Matrix room memberships for {entity_name}",
        )

    def _bind_trigger_runtimes(self) -> None:
        """Bind external-trigger, computer, and call-transcript work once their targets run, never after shutdown began."""
        # The call-transcript binder starts a polling loop even with an empty fleet.
        if self.no_matrix or not self.running or self._shutdown_pending():
            return
        for binder in self._runtime_binders:
            binder.bind_if_ready(self.config, self.agent_bots)

    async def _end_entity_replies(self, entity_names: set[str]) -> None:
        """End the journal replies of removed entities; no bot remains to finish them."""
        await self.event_journal_store().end_entity_replies(entity_names.__contains__, now_ns=time.time_ns())

    def _shutdown_pending(self) -> bool:
        return self._stopping or (self.shutdown_requested is not None and self.shutdown_requested.is_set())

    def _plugin_reload_available(self, *, watcher: bool) -> bool:
        if self._shutdown_pending():
            if watcher:
                return False
            msg = "Plugin reload unavailable during shutdown."
            raise RuntimeError(msg)
        if not self.running:
            msg = "Plugin reload unavailable until startup finishes."
            raise RuntimeError(msg)
        return True

    def _commit_plugins(self, staged: _StagedPlugins, config: Config) -> PluginReloadResult:
        """Publish the staged plugins, hooks and watcher baselines together."""
        if self._stopping:
            msg = "Cannot publish plugins during shutdown."
            raise RuntimeError(msg)
        result = publish_plugins(staged.generation)
        self._plugin_generation = staged.generation
        self.config = config
        self.hook_registry_state.registry = config_plugins(config, self.runtime_paths).hooks
        if staged.watch is not None:
            self.plugin_watch.replace_snapshots(*staged.watch)
        reset_worker_launch_config()
        for skipped in result.skipped:
            logger.warning("Plugin skipped", plugin_path=skipped.path, error=str(skipped.error))
        return result

    @overload
    async def reload_plugins_now(
        self,
        *,
        source: str,
        changed_paths: tuple[Path, ...] = (),
    ) -> PluginReloadResult: ...

    @overload
    async def reload_plugins_now(
        self,
        *,
        source: str,
        changed_paths: tuple[Path, ...] = (),
        expected_revision: int,
        only_if_idle: bool = False,
    ) -> PluginReloadResult | None: ...

    async def reload_plugins_now(
        self,
        *,
        source: str,
        changed_paths: tuple[Path, ...] = (),
        expected_revision: int | None = None,
        only_if_idle: bool = False,
    ) -> PluginReloadResult | None:
        """Rebuild and atomically swap the live plugin registry snapshot."""
        watcher = expected_revision is not None
        if not self._plugin_reload_available(watcher=watcher):
            return None
        async with self._config_update_lock:
            if not self._plugin_reload_available(watcher=watcher):
                return None
            if expected_revision is not None and self.plugin_watch.revision != expected_revision:
                logger.info(
                    "Skipping stale watcher plugin reload",
                    expected_revision=expected_revision,
                    current_revision=self.plugin_watch.revision,
                )
                return None
            config = self.config
            try:
                await self._script_runtime.interrupt_for_plugin_reload(only_if_idle=only_if_idle)
            except ScriptReloadBlockedError as exc:
                raise PluginReloadDeferredError(str(exc)) from exc
            try:
                if not self._plugin_reload_available(watcher=watcher):
                    return None
                logger.info(
                    "Reloading plugins",
                    source=source,
                    changed_paths=[str(path) for path in changed_paths],
                )
                watch = self.plugin_watch.capture(config)
                try:
                    staged = await self._prepare_serving_plugins(config, watch)
                except Exception as exc:
                    logger.warning(
                        "Plugin reload failed; the previous plugins stay active",
                        source=source,
                        error=str(exc),
                    )
                    raise
                async with self._plugin_publication(staged):
                    if not self._plugin_reload_available(watcher=watcher):
                        return None
                    result = self._commit_plugins(staged, config)
                await self._plugin_lifespans.apply_published()
                logger.info(
                    "Plugin reload complete",
                    source=source,
                    active_plugins=list(result.active_plugin_names),
                    cancelled_task_count=result.cancelled_task_count,
                )
                return result
            finally:
                await self._script_runtime.finish_reload()

    @contextmanager
    def _use_incoming_reload_config(self, config: Config) -> Iterator[None]:
        """Expose incoming policy during reload teardown before publication."""
        # The config update lock serializes reloads, so this scope never nests.
        self._incoming_reload_config = config
        try:
            yield
        finally:
            self._incoming_reload_config = None

    def effective_policy_config(self) -> Config:
        """Return the incoming config during reload teardown, otherwise the published config."""
        return self._incoming_reload_config or self.config

    def hold_published_config(self, runtime_paths: RuntimePaths) -> AbstractContextManager[Config]:
        """Hold the editor and broker's published config for a synchronous Agent Keys operation."""
        if runtime_paths != self.runtime_paths:
            msg = "The published configuration is unavailable for this runtime."
            raise ValueError(msg)
        return hold_published_config(runtime_paths, api_enabled=self.api_enabled)

    @asynccontextmanager
    async def hold_agent_keys_edit_config(self) -> AsyncIterator[None]:
        """Serialize approved Agent Keys writes without waiting behind a config update."""
        async with self._agent_keys_edit_lock:
            # Reload may be draining this job, so refuse rather than waiting behind it.
            try:
                async with asyncio.timeout(0):
                    await self._config_update_lock.acquire()
            except TimeoutError:
                msg = "Runtime configuration is being updated; the edit was not saved."
                raise ValueError(msg) from None
            try:
                yield
            finally:
                self._config_update_lock.release()

    def authorize_retained_tool_call(self, config: Config, owner: ToolExecutionIdentity, call: JobCall) -> None:
        """Recheck the call's exact grant against the supplied policy without reading another config."""
        self._tool_job_runtime.authorize_execution_for_config(config, owner, call.tool, call.arguments)

    def _publish_config(self, plan: ConfigUpdatePlan, staged: _StagedPlugins | None) -> None:
        """Make the new config, its plugins, and its hook registry live in one step, with what running bots derive."""
        if self.config_reload.shutting_down:
            msg = "Cannot publish configuration during shutdown."
            raise RuntimeError(msg)
        current_config, new_config = self.config, plan.new_config
        if staged is None:
            self.config = new_config
            # Equal plugin entries compose the hooks already live.
            self.plugin_watch.sync_roots(new_config)
            reset_worker_launch_config()
        else:
            self._commit_plugins(staged, new_config)
        self._call_transcripts_runtime.apply_published_config(new_config)
        handle_embedder_config_reload(current_config, new_config, self.runtime_paths)
        if plan.reply_membership_policy_changed:
            self.agent_reply_membership_sync.invalidate(new_config, reason="config_reload")
        for bot in self.agent_bots.values():
            bot.apply_published_config()

    async def _prepare_serving_plugins(self, config: Config, watch: _PluginWatchCapture) -> _StagedPlugins:
        """Prepare fresh code under the import lock, then activate its providers outside the lock."""
        generation = prepare_plugins(config, self.runtime_paths)
        try:
            plugins = ConfigPlugins.of(generation, config, self.runtime_paths)
            validate_tool_registry(config, plugins.tools)
            return _StagedPlugins((await bind_memory(config, plugins)).generation, watch)
        except BaseException:
            dispose_plugins(generation)
            raise

    async def _stage_plugins(self, plan: ConfigUpdatePlan) -> _StagedPlugins | None:
        """Stage code or selection changes before any bot stops."""
        config = plan.new_config
        if plan.plugin_changes or plan.model_stage_changed:
            watch = self.plugin_watch.capture(config)
            return await self._prepare_serving_plugins(config, watch)
        old = self._plugin_generation
        if old is None:
            validate_memory_plugins(config, ())
            return None
        plugins = ConfigPlugins.of(old, config, self.runtime_paths)
        selectors = memory_plugin_selectors(config)
        if set(selectors.values()) == set(memory_plugin_selectors(self.config).values()):
            validate_memory_plugins(config, plugins.memory_factories(), selectors=selectors)
            return None
        serving = await bind_memory(config, plugins, retain=old.memory)
        return _StagedPlugins(serving.generation, None)

    @asynccontextmanager
    async def _plugin_publication(self, staged: _StagedPlugins | None) -> AsyncIterator[None]:
        """Unwind an unpublished candidate or retire the replaced owner, even if adoption raises."""
        if staged is None:
            yield
            return
        previous = self._plugin_generation
        try:
            yield
        finally:
            if self._plugin_generation is staged.generation:
                if previous is not None:
                    await retire_memory(previous)
            else:
                try:
                    await retire_memory(staged.generation)
                finally:
                    if staged.watch is not None:
                        dispose_plugins(staged.generation)

    async def _prepare_startup_plugins(self, config: Config) -> _StagedPlugins:
        try:
            return await self._prepare_serving_plugins(config, self.plugin_watch.capture(config))
        except PluginValidationError as exc:
            # Only invalid contracts or configuration are permanent; provider outages must allow retries.
            raise PermanentStartupError(str(exc)) from exc

    async def _publish_startup_plugins(self) -> None:
        config = self.config
        staged = await self._prepare_startup_plugins(config)
        async with self._plugin_publication(staged):
            self._commit_plugins(staged, config)
        await self._plugin_lifespans.apply_published()

    async def initialize(self, *, sync_mcp: bool = True) -> None:
        """Initialize all managed bots, syncing MCP unless startup will do so in parallel."""
        set_runtime_starting("Preparing agents")
        logger.info("Initializing multi-agent system...")

        config = self.config
        await preload_matrix_call_dependencies(config, self.runtime_paths)
        freeze_startup_heap()
        staged = await self._prepare_startup_plugins(config)
        async with self._plugin_publication(staged):
            entity_names = configured_entity_names(config)
            entity_users = await prepare_managed_accounts(
                config,
                self.runtime_paths,
                entity_names,
                include_internal_user=True,
                update_runtime_state=not self.running,
            )
            self.agent_reply_memberships.invalidate(config, reason="initial_config")
            if not self._journal_held:
                await self._bind_event_journal()
            await self._tool_job_runtime.initialize()
            self._commit_plugins(staged, config)
        await self._plugin_lifespans.apply_published()
        warn_about_config_risks(config, self.runtime_paths)
        if sync_mcp:
            await self._sync_mcp_manager(config)
        self._configure_approval_store_transport()
        for entity_name in entity_names:
            self.fleet.add(entity_name, self._create_managed_bot(entity_name, entity_users[entity_name]))

        logger.info("Initialized agent bots", count=len(self.agent_bots))

    async def start(self) -> None:
        """Start all agent bots from the config startup loaded and publish readiness state."""
        start_loading_o200k()
        try:
            if self.no_matrix:
                await self._start_api_only()
            else:
                await self._start_runtime()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            set_runtime_failed(str(exc))
            raise

    async def _start_api_only(self) -> None:
        shutdown = self._reset_runtime_shutdown_event()
        config = self.config
        async with self.config_reload.startup_publication_admission() as apply_lock, apply_lock:
            await apply_api_only_config(
                config,
                self.runtime_paths,
                publish=self._publish_startup_plugins,
                sync_mcp=self._sync_mcp_manager,
                services=self._services,
            )
            if not self._shutdown_pending():
                self.running = True
                self.config_reload.startup_published(config)
                set_runtime_ready()
                self._runtime_ready_event.set()
        await shutdown.wait()

    async def wait_until_runtime_ready(self) -> None:
        """Return once startup has published runtime readiness."""
        await self._runtime_ready_event.wait()

    def service_hook_bindings(self) -> HookBindings:
        """Return the hook bindings of the runtime's own emissions, which each room's poster and steward back."""
        return service_hook_bindings(self, self._hook_lifetime)

    def room_steward(self, room_id: str) -> AgentBot | None:
        """Return the bot that does one room's shared invisible work now."""
        return room_steward(self.agent_bots, room_id)

    def http_room_steward(self, room_id: str) -> AgentBot | None:
        """Return the room's primary Matrix HTTP discovery peer, independently of the room's other duties."""
        return http_room_steward(self.agent_bots, room_id, self.runtime_paths)

    def room_poster(self, room_id: str, sender: tuple[str | None, str] | None = None) -> AgentBot | None:
        """Return the bot that posts in one room where no agent answers, for a retry only its first sender."""
        return room_poster(self.agent_bots, room_id, sender)

    def running_entity_client(self, entity_name: str) -> nio.AsyncClient | None:
        """Return the Matrix client of one running managed entity."""
        bot = self.agent_bots.get(entity_name)
        if bot is None or not bot.running:
            return None
        return bot.client

    async def open_reply_event_id(self, entity_name: str, room_id: str, thread_id: str | None) -> str | None:
        """Return the event of one running managed entity's unfinished reply in one conversation."""
        bot = self.agent_bots.get(entity_name)
        if bot is None or not bot.running:
            return None
        return await bot.journal_principal().replies.open_event_id(room_id, thread_id)

    async def redacted_event_ids(
        self,
        entity_name: str,
        room_id: str,
        event_ids: tuple[str, ...],
    ) -> frozenset[str] | None:
        """Return which of a room's events one managed entity saw redacted, or None until it is running and synced.

        Redactions made while the entity was stopped reach its journal only with its first sync.
        """
        bot = self.agent_bots.get(entity_name)
        if bot is None or not bot.running or not bot.first_sync_complete:
            return None
        return await bot.redacted_event_ids(room_id, event_ids)

    def _log_degraded_startup(self, failed_agents: list[str]) -> None:
        """Log degraded startup status for the bots that did not start."""
        if failed_agents:
            logger.warning(
                "System starting in degraded mode",
                failed_agents=failed_agents,
                failed_agent_count=len(failed_agents),
                operational_agent_count=len(self.agent_bots) - len(failed_agents),
                total_agent_count=len(self.agent_bots),
            )
            return
        logger.info("All agent bots started successfully")

    async def _after_config_reload(self) -> None:
        self._desktop_shares_changed.set()
        await self._rooms.publish_room_state()

    async def publish_desktop_shares(self) -> None:
        """Run the paired install's discovery publication without blocking startup or reload."""
        await self.wait_until_runtime_ready()
        await run_desktop_pairing_share_publication(
            self.runtime_paths,
            applied_config=self.applied_config,
            running_bots=lambda: self.agent_bots,
            changed=self._desktop_shares_changed,
        )

    async def handle_bot_ready(self, bot: AgentBot) -> None:
        """Handle bot-ready notifications through the public runtime protocol."""
        self._desktop_shares_changed.set()
        if self.config.personal_room_settings_for(bot.agent_name) is not None:
            for observer in self.agent_bots.values():
                observer.personal_room_target_ready()
        self.turn_recovery.schedule()
        self._workflow_runtime.wake_control_feedback()

    def _personal_room_root_space_ready(self) -> None:
        if self._stopping:
            return
        for bot in self.agent_bots.values():
            bot.personal_room_root_space_ready()

    async def refresh_agent_reply_memberships(self) -> RefreshOutcome:
        """Refresh room-backed reply grants, each room read through the one synced bot that observes it."""
        config = self.config
        observers = partial(membership_observers, self.agent_bots)
        outcome = await self.agent_reply_memberships.refresh(config, self.runtime_paths, observers)
        if outcome != "voided":
            self.turn_recovery.schedule()
            self._workflow_runtime.wake_control_feedback()
        await self.agent_reply_membership_sync.apply_grant_change(refresh_outcome=outcome)
        return outcome

    async def refresh_agent_reply_memberships_when_needed(self) -> None:
        """Refresh room-backed reply grants as above when they need it, for an access check.

        A refresh in flight serves instead of another, so every refresh runs once and with the runtime's follow-up.
        """
        membership_sync = self.agent_reply_membership_sync
        await membership_sync.refresh_for_access_check(self.config, self.refresh_agent_reply_memberships)

    async def _end_unconfigured_entity_replies(self, config: Config) -> None:
        """End the replies of entities removed while MindRoom was stopped; no bot finishes them."""
        configured = set(configured_entity_names(config))
        await self.event_journal_store().end_entity_replies(
            lambda entity_name: entity_name not in configured,
            now_ns=time.time_ns(),
        )

    async def _sync_mcp_and_start_bots(self) -> EntityStartResults:
        """Start independent bots during MCP discovery, then try the bots that need a required server."""
        config = self.config
        required_servers = {sid for sid, server in config.mcp_servers.items() if server.enabled and server.required}
        names = self.fleet.names
        deferred = mcp_dependents(config, required_servers) & names if required_servers else set()

        async def start_after_mcp_sync() -> EntityStartResults:
            await self._sync_mcp_manager(config)
            return await self.fleet.try_start(deferred) if deferred else EntityStartResults()

        mcp_task = asyncio.create_task(start_after_mcp_sync(), name="startup_mcp_and_deferred_bots")
        bot_task = asyncio.create_task(self.fleet.try_start(names - deferred), name="startup_immediate_bots")
        try:
            results, deferred_results = await asyncio.gather(bot_task, mcp_task)
        except BaseException:
            for task in (mcp_task, bot_task):
                if not task.done() and not task.cancelling():
                    task.cancel()
            await asyncio.gather(mcp_task, bot_task, return_exceptions=True)
            raise

        results.started_bots.extend(deferred_results.started_bots)
        results.retryable_entities.extend(deferred_results.retryable_entities)
        results.permanently_failed_entities.extend(deferred_results.permanently_failed_entities)
        return results

    async def _start_runtime(self) -> None:  # noqa: PLR0915 - one ordered startup sequence
        """Run the startup sequence before handing off to the sync loops."""
        self._stopping = False
        runtime_shutdown_event = self._reset_runtime_shutdown_event()
        self._runtime_ready_event.clear()
        self._approval_recovery.reset_startup_cleanup_gate()
        phase_started = log_startup_phase_started("wait_for_matrix_homeserver")
        await wait_for_matrix_homeserver(runtime_paths=self.runtime_paths)
        log_startup_phase_finished("wait_for_matrix_homeserver", phase_started)

        initializing = not self.agent_bots
        if initializing:
            phase_started = log_startup_phase_started("initialize_runtime")
            await self.initialize(sync_mcp=False)
            log_startup_phase_finished("initialize_runtime", phase_started)

        set_runtime_starting("Starting Matrix bot accounts")
        phase_started = log_startup_phase_started("start_bots")
        start_results = await (
            self._sync_mcp_and_start_bots() if initializing else self.fleet.try_start(self.fleet.names)
        )
        log_startup_phase_finished("start_bots", phase_started)

        started_bots = start_results.started_bots
        self._log_degraded_startup(
            [*start_results.retryable_entities, *start_results.permanently_failed_entities],
        )

        config = self.config
        await self._end_unconfigured_entity_replies(config)
        self._log_mcp_degraded_entities(config)
        self._rooms.resolve_aliases(started_bots, config)
        phase_started = log_startup_phase_started("bind_runtime_support")
        await self._start_runtime_support()
        log_startup_phase_finished("bind_runtime_support", phase_started)

        async with self.config_reload.startup_publication_admission() as apply_lock:
            if runtime_shutdown_event.is_set():
                return
            self.running = True

            # Owned membership commands need the source and admission pump.
            # Semantic dispatch stays parked until initial runtime publication.
            set_runtime_starting("Starting Matrix ingestion loops")
            phase_started = log_startup_phase_started("start_matrix_sync_loops")
            self.fleet.start_sync(started_bots)
            log_startup_phase_finished("start_matrix_sync_loops", phase_started)
            first_sync_deadline = self._first_sync_deadline()

            # Scheduled before the wait, which a reload may run in: replacing a bot ends its retry.
            self.fleet.schedule_retries(start_results.retryable_entities)
            # Only room-backed reply grants gate global publication on first sync and a bounded refresh.
            # Room setup stays detached; sources that still need a grant replay when that grant is published.
            if self.agent_reply_memberships.needs_refresh(config):
                set_runtime_starting("Waiting for the first Matrix sync")
                if not await self._wait_for_first_syncs(
                    runtime_shutdown_event,
                    started_bots,
                    deadline=first_sync_deadline,
                ):
                    return

            # The wait above holds no apply lock; a replacement that began during it finishes before publication.
            async with apply_lock:
                if runtime_shutdown_event.is_set():
                    return
                create_background_task(
                    check_embedder_health(self.config, self.runtime_paths, reason="startup"),
                    name="embedder_startup_health_check",
                )
                self.config_reload.startup_published(config)
                if not self._stopping:
                    bind_tool_approval_decisions(self)
                    bind_interactive_answers(self)
                    await self._reminders.sync(self.config)
                    await self._budgets.sync(self.config)
                maintenance_bots = self._running_bots_for_entities(self.agent_bots)
                self._startup_maintenance.start(
                    maintenance_bots,
                    self.config,
                    first_sync_deadline=first_sync_deadline if set(maintenance_bots).issubset(started_bots) else None,
                )
                set_runtime_ready()
                self._runtime_ready_event.set()
                self.turn_recovery.schedule()
                defer_service_bot_ready = has_service_bot_ready_hooks(self.hook_registry) and any(
                    not bot.first_sync_complete for bot in maintenance_bots
                )
                emit_service_bot_ready = None if defer_service_bot_ready else service_bot_ready_emission(self)

        if defer_service_bot_ready:
            # Readiness and recovery need not wait for the room list service hooks receive.
            emit_service_bot_ready = await self._capture_service_bot_ready_after_first_syncs(
                runtime_shutdown_event,
                apply_lock,
                deadline=first_sync_deadline,
            )

        # Stay alive until explicit shutdown. Hot reload replaces the fleet's sync
        # tasks, so awaiting the initial task generation would let a
        # config-triggered restart look like normal orchestrator completion.
        if emit_service_bot_ready is not None and not runtime_shutdown_event.is_set():
            await emit_service_bot_ready()
        await runtime_shutdown_event.wait()

    async def _capture_service_bot_ready_after_first_syncs(
        self,
        runtime_shutdown_event: asyncio.Event,
        apply_lock: asyncio.Lock,
        *,
        deadline: float,
    ) -> Callable[[], Awaitable[None]] | None:
        """Capture service readiness for the live fleet, rechecking for replacements within the startup deadline."""
        emission: Callable[[], Awaitable[None]] | None = None

        async def wait_and_capture() -> None:
            nonlocal emission
            try:
                while True:
                    async with apply_lock:
                        if runtime_shutdown_event.is_set() or not has_service_bot_ready_hooks(self.hook_registry):
                            return
                        unsynced = [
                            bot
                            for bot in self._running_bots_for_entities(self.agent_bots)
                            if not bot.first_sync_complete
                        ]
                        # Match the poller's predicate so a NaN deadline ends both waits.
                        timed_out = bool(unsynced) and not (time.monotonic() < deadline)
                        if not unsynced or timed_out:
                            if timed_out:
                                logger.warning(
                                    "service_bot_ready_first_sync_timeout",
                                    unsynced_count=len(unsynced),
                                    unsynced_bots=sorted(bot.agent_name for bot in unsynced),
                                )
                            emission = service_bot_ready_emission(self)
                            return
                    await self._wait_for_bots_first_sync(unsynced, deadline)
            except Exception:
                # The startup waiter drains task exceptions, so log the failure here.
                logger.exception("service_bot_ready_capture_failed")

        if not await self._wait_for_startup_step(runtime_shutdown_event, wait_and_capture()):
            return None
        return emission

    def _first_sync_deadline(self) -> float:
        return time.monotonic() + matrix_sync_startup_timeout_seconds(self.runtime_paths)

    async def _wait_for_bots_first_sync(self, bots: list[AgentBot], deadline: float) -> None:
        """Wait until every running bot in *bots* synced once, stopped, or reached the first-sync deadline."""
        # Polled, because a bot's stop has no event to await.
        while time.monotonic() < deadline and any(  # noqa: ASYNC110
            bot.running and not bot.first_sync_complete for bot in bots
        ):
            await asyncio.sleep(_FIRST_SYNC_POLL_SECONDS)

    async def _wait_for_first_syncs(
        self,
        runtime_shutdown_event: asyncio.Event,
        started_bots: list[AgentBot],
        *,
        deadline: float,
    ) -> bool:
        """Wait for first sync and a bounded room-backed grant refresh; return False if shutdown interrupts either.

        First-sync waiting ends when bots have synced, stopped, or reached the deadline. Grants that still need
        an unsynced bot stay closed until it syncs and a later refresh publishes them.
        """
        if not await self._wait_for_startup_step(
            runtime_shutdown_event,
            self._wait_for_bots_first_sync(started_bots, deadline),
        ):
            return False
        # Sync frames only request the rebuild; startup publication alone waits for it, at most 10 s.
        return await self._wait_for_startup_step(
            runtime_shutdown_event,
            self.agent_reply_membership_sync.refresh_if_needed(self.config, self.refresh_agent_reply_memberships),
        )

    @staticmethod
    async def _wait_for_startup_step(
        runtime_shutdown_event: asyncio.Event,
        step: Coroutine[object, object, None],
    ) -> bool:
        """Let shutdown interrupt a startup step and drain both waiters before returning."""
        ready_wait = asyncio.create_task(step)
        shutdown_wait = asyncio.create_task(runtime_shutdown_event.wait())
        try:
            await asyncio.wait({ready_wait, shutdown_wait}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (ready_wait, shutdown_wait):
                if not task.done():
                    task.cancel()
            await asyncio.gather(ready_wait, shutdown_wait, return_exceptions=True)
        return not runtime_shutdown_event.is_set()

    async def _refresh_running_bots(self, previous_config: Config) -> None:
        """Let each bot this reload keeps running show its presence and server state under the published config."""
        for entity_name, bot in self.agent_bots.items():
            try:
                await bot.refresh_presence()
            except Exception:
                logger.exception("bot_presence_update_failed", agent=entity_name)
            logger.debug("bot_config_updated", agent=entity_name)
        # Each bot writes only its own state, so a slow homeserver need not hold the reload for a timeout per bot.
        await asyncio.gather(*(bot.refresh_server_state(previous_config) for bot in self.agent_bots.values()))

    async def _emit_config_reloaded(self, plan: ConfigUpdatePlan, changed_entities: set[str]) -> None:
        """Emit the config:reloaded observer event after applying a new snapshot."""
        if not self.hook_registry.has_hooks(EVENT_CONFIG_RELOADED):
            return

        context = ConfigReloadedContext(
            **self.service_hook_bindings().context_kwargs(
                EVENT_CONFIG_RELOADED,
                config=plan.new_config,
                runtime_paths=self.runtime_paths,
                correlation_id=f"config-reload:{uuid4().hex}",
            ),
            changed_entities=tuple(sorted(changed_entities)),
            added_entities=tuple(sorted(plan.start)),
            removed_entities=tuple(sorted(plan.remove)),
            plugin_changes=plan.plugin_changes,
        )
        await emit(self.hook_registry, EVENT_CONFIG_RELOADED, context)

    async def _handle_mcp_catalog_change(self, server_id: str) -> None:
        """Restart entities that reference one changed MCP catalog."""
        try:
            if not self.running:
                return
            if not catalog_change_restarts(self.config, {server_id}, self.fleet.names):
                return
            await self.config_reload.apply_with_response_admission(
                partial(self._apply_mcp_catalog_change, server_id),
                operation_name="MCP catalog restart",
                request_is_current=lambda: self.running,
            )
        finally:
            # A restart that ends without applying must not absorb later changes.
            if self._pending_mcp_catalog_restarts.get(server_id) is asyncio.current_task():
                del self._pending_mcp_catalog_restarts[server_id]

    async def _notify_mcp_catalog_change(self, server_id: str) -> None:
        """Schedule a catalog restart so an admitted MCP call can release first."""
        # A queued restart reads the catalog only when it applies, so it already covers this change.
        if not self.running or server_id in self._pending_mcp_catalog_restarts:
            return
        self._pending_mcp_catalog_restarts[server_id] = create_background_task(
            self._handle_mcp_catalog_change(server_id),
            name=f"mcp_catalog_change:{server_id}",
            owner=self._mcp_catalog_change_task_owner,
            # A tool call can report the change, and the bots this restarts must not inherit its turn's context.
            context=Context(),
        )

    async def _apply_mcp_catalog_change(self, server_id: str) -> None:
        """Apply one MCP catalog-triggered entity replacement."""
        async with self._config_update_lock:
            # This restart reads the catalog next, so changes reported from here on need their own restart.
            self._pending_mcp_catalog_restarts.pop(server_id, None)
            if not self.running:
                return
            config = self.config
            changed_entities = catalog_change_restarts(config, {server_id}, self.fleet.names)
            if not changed_entities:
                return
            logger.info(
                "Restarting entities after MCP catalog change",
                server_id=server_id,
                entities=sorted(changed_entities),
            )
            async with self._paused_startup_maintenance():
                async with self._skill_reviews.fence_agents(changed_entities):
                    start_results = await self.fleet.replace(changed_entities)
                await self._set_up_rooms_then_bind(start_results.started_bots)
                if start_results.permanently_failed_entities:
                    logger.warning(
                        "MCP catalog restart left some bots disabled",
                        server_id=server_id,
                        entities=start_results.permanently_failed_entities,
                    )

    def _startup_maintenance_config(self) -> Config | None:
        return self.config if self.running and not self.config_reload.shutting_down else None

    def _paused_startup_maintenance(self) -> AbstractAsyncContextManager[bool]:
        """Pause maintenance under the apply lock, then replay it with the live fleet."""
        return self._startup_maintenance.paused(
            config_provider=self._startup_maintenance_config,
            running_bots=lambda: self._running_bots_for_entities(self.agent_bots),
        )

    async def _reconcile_post_update_rooms(
        self,
        plan: ConfigUpdatePlan,
        changed_entities: set[str],
    ) -> None:
        """Reconcile rooms and memberships after entity/config updates."""
        bots_to_setup = self._running_bots_for_entities(changed_entities | plan.reconcile_rooms)
        if bots_to_setup or plan.mindroom_user_changed or plan.room_access_changed or plan.authorization_changed:
            await self._rooms.setup(bots_to_setup)
            return
        if plan.matrix_space_changed:
            await self._rooms.link_root_space(await self._rooms.ensure_rooms_exist())
        if plan.server_emoji_changed:
            await self._rooms.ensure_server_emoji_room()

    async def _finalize_config_reload(
        self,
        current_config: Config,
        plan: ConfigUpdatePlan,
        changed_entities: set[str],
    ) -> None:
        """Publish post-reload runtime services and external trigger delivery binding."""
        await self._sync_runtime_support_services(plan.new_config, previous_config=current_config)
        await self._approval_recovery.mark_startup_runtime_support_ready()
        self._bind_trigger_runtimes()
        await self._emit_config_reloaded(plan, changed_entities)

    async def _publish_api_only_reload(self, plan: ConfigUpdatePlan) -> None:
        staged = await self._stage_plugins(plan)
        async with self._plugin_publication(staged):
            self._publish_config(plan, staged)
        await self._plugin_lifespans.apply_published()

    async def _apply_api_only_update_plan(self, current_config: Config, plan: ConfigUpdatePlan) -> bool:
        await apply_api_only_config(
            plan.new_config,
            self.runtime_paths,
            publish=partial(self._publish_api_only_reload, plan),
            previous=current_config,
            sync_mcp=self._sync_mcp_manager,
            services=self._services,
        )
        before, after = current_config.agents | current_config.teams, plan.new_config.agents | plan.new_config.teams
        added, removed = frozenset(after.keys() - before.keys()), frozenset(before.keys() - after.keys())
        edited = {name for name in before.keys() & after.keys() if before[name] != after[name]}
        await self._emit_config_reloaded(replace(plan, start=added, remove=removed), edited | added)
        return current_config.agents.keys() != plan.new_config.agents.keys()

    async def _apply_config_update_plan(self, current_config: Config, plan: ConfigUpdatePlan) -> bool:  # noqa: PLR0915
        """Apply one computed config update plan: stop what changes, publish the new config, then start."""
        # Accounts are ready, and their names checked, before anything stops or the config publishes.
        if plan.start or plan.restart or plan.mindroom_user_changed:
            await prepare_managed_accounts(
                plan.new_config,
                self.runtime_paths,
                sorted(plan.start | plan.restart),
                include_internal_user=plan.mindroom_user_changed,
                update_runtime_state=not self.running,
            )
        await self._script_runtime.apply_update_plan(plan)
        try:
            async with self._paused_startup_maintenance() as startup_maintenance_pending:
                staged = await self._stage_plugins(plan)
                async with self._plugin_publication(staged):
                    with self._use_incoming_reload_config(plan.new_config):
                        async with self._skill_reviews.fence_agents(plan.remove | plan.restart | plan.stop):
                            # Remove first, while these bots can still edit approval cards and before the owner can kick them.
                            unsettled_removals = await self.fleet.remove(plan.remove)
                            await self.fleet.stop(plan.restart | plan.stop, intent=CONFIG_RELOAD_SHUTDOWN)
                    self._publish_config(plan, staged)
                    await self._owner_devices.sync(self.config)
                await self._skill_reviews.on_config_reload(current_config, plan.new_config)
                await self._plugin_lifespans.apply_published()
                # Now that the removal is published, recovery can judge the removed owners as gone.
                await self._approval_recovery.reconcile_unavailable_entities(unsettled_removals)
                await self._script_runtime.reopen_script_calls()
                catalog_changed = await self._sync_mcp_manager(plan.new_config)
                logger.info(
                    "updating_config_authorization",
                    platform_administrator_ids=plan.new_config.administrators,
                )
                try:
                    warn_about_config_risks(plan.new_config, self.runtime_paths)
                except Exception:
                    logger.warning("config_risk_warning_failed", exc_info=True)
                self._computer_runtime.unbind()
                catalog_restarts, deferred_catalog_servers = catalog_refresh_restarts(
                    plan,
                    catalog_changed,
                    self.fleet.names,
                )
                for deferred_server_id in deferred_catalog_servers:
                    # Replies may still be running, so these dependents restart behind their own drain.
                    await self._notify_mcp_catalog_change(deferred_server_id)
                async with self._skill_reviews.fence_agents(catalog_restarts):
                    await self.fleet.stop(catalog_restarts)
                await self._refresh_running_bots(current_config)

                changed_entities = set(plan.restart | plan.start | catalog_restarts)
                await self.fleet.create(changed_entities)
                start_results = await self.fleet.start(changed_entities)
                if not startup_maintenance_pending and any(
                    bot.agent_name == ROUTER_AGENT_NAME for bot in start_results.started_bots
                ):
                    await self._cleanup_orphaned_bots(plan.new_config)
                updated_entities = changed_entities | plan.live_updated
                try:
                    await self._reconcile_post_update_rooms(plan, changed_entities)
                except Exception:
                    # The new config is published, so what serves it still binds when its rooms could not be settled.
                    try:
                        await self._finalize_config_reload(current_config, plan, updated_entities)
                    except Exception:
                        logger.exception("config_reload_finalize_failed_after_room_setup_failed")
                    raise
                if start_results.permanently_failed_entities:
                    logger.warning(
                        "Configuration update left some bots disabled due to permanent startup errors",
                        agent_names=start_results.permanently_failed_entities,
                    )

                await self._finalize_config_reload(current_config, plan, updated_entities)
                logger.info("configuration_update_complete", affected_bot_count=len(changed_entities))
                return bool(changed_entities)
        finally:
            await self._script_runtime.reopen_script_calls()

    async def _bind_event_journal(self, *, blockers: list[str] | None = None) -> None:
        """Refuse startup unless the configured database is this install's journal.

        Runs before any bot is created, so a store this install is not bound to
        is never written to: opening a stranger's journal would take over its
        outbox and recovery work, and opening a fresh one would replay and
        re-answer a past that already happened.
        """
        config = self.config
        store = self.event_journal_store()
        identity = await bind_event_journal(
            store,
            journal_config=config.event_journal,
            runtime_paths=self.runtime_paths,
            storage_path=self.runtime_paths.storage_root,
        )
        # Storage roots bound to one database share its identity: a second
        # runtime against it would answer every message again.
        if not await store.hold_exclusively(identity):
            msg = "Another MindRoom runtime is already using this event journal"
            raise PermanentStartupError(msg)
        self._journal_held = True
        workflow_store = self.workflow_engine.store
        if workflow_store.is_postgres and not await run_blocking_until_complete(
            workflow_store.bind_maintenance_to_journal,
            identity,
        ):
            msg = "PostgreSQL workflow schema belongs to another event journal; use a separate workflow schema."
            raise PermanentStartupError(msg)
        await import_all_legacy_ledger_files(store, storage_path=self.runtime_paths.storage_root, blockers=blockers)
        # Every bot follows the paused replies of its principal from these on.
        await store.load_approval_signals()
        # Each paused turn ends as its approval does: the approval's end is the one place every paused turn ends.
        store.approval_signals.follow_ended_approvals(self._end_paused_turn)
        activity = AgentActivityRecorder(self.runtime_paths.storage_root)
        try:
            await activity.start()
        except Exception as error:
            logger.warning("agent_activity_start_failed", error_type=type(error).__name__)
            return
        self._activity = activity

        def record_approval(card: ShownCard | DecidedCard) -> None:
            record_approval_activity(
                self.config,
                self.runtime_paths,
                card,
                decision_status=card.status if isinstance(card, DecidedCard) else None,
                related_agents=(agent_of_principal(card.sender_principal_id),) if card.sender_principal_id else (),
            )

        self._stop_activity_signals = (
            store.approval_signals.follow_shown_cards(record_approval),
            store.approval_signals.follow_decided_cards(record_approval),
        )

    def _end_paused_turn(self, ended: EndedApproval) -> None:
        """End a paused turn through the bot of its entity, or through any running bot for an entity now gone."""
        running = self._running_bots_for_entities(self.agent_bots)
        bot = self.agent_bots.get(ended.continuation.entity_name) or (running[0] if running else None)
        if bot is not None:
            bot.end_paused_turn(ended)

    async def event_journal_still_usable(self) -> bool:
        """Return whether this runtime still holds the journal it claimed and can still use it; true before it claims one."""
        journal = self._open_journal
        return journal is None or not self._journal_held or await journal.store.still_usable()

    async def _audit_redactions(self, refs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
        """Return the refs to mask, including any whose sync gaps could not be repaired."""
        journal = self._open_journal
        if journal is None:
            return set(refs)

        async def repair(room_id: str, bot: AgentBot) -> None:
            client = bot.client
            if not bot.running or client is None or room_id not in client.rooms or not bot.first_sync_complete:
                return
            # The follow-up journal read, not a successful return, establishes coverage.
            with suppress(Exception):
                async with asyncio.timeout(5):
                    await bot.conversation_reader.hydrator.repair_room_history(room_id)

        uncovered: set[str] = set()
        candidates: dict[str, dict[str, AgentBot]] = {}
        bots = self.agent_bots.values()
        for room_id in dict.fromkeys(room for room, _ in refs):
            joined = [bot for bot in bots if bot.running and bot.client is not None and room_id in bot.client.rooms]
            if not joined or any(not bot.first_sync_complete for bot in joined):
                uncovered.add(room_id)
            else:
                candidates[room_id] = {
                    journal_principal_id(bot.agent_name, bot.matrix_id.full_id): bot for bot in joined
                }

        unfinished = await journal.store.unfinished_room_history_recovery_principals(list(candidates))
        if unfinished:
            repairs = (
                (room_id, bot)
                for room_id, principals in unfinished.items()
                for principal_id in principals
                if (bot := candidates[room_id].get(principal_id)) is not None
            )
            for batch in batched(repairs, 16, strict=False):
                await asyncio.gather(*(repair(room_id, bot) for room_id, bot in batch))
        snapshot_unfinished, redacted = await journal.store.audit_redactions_snapshot(
            list(candidates),
            [ref for ref in refs if ref[0] not in uncovered],
        )
        uncovered.update(snapshot_unfinished)
        return redacted | {ref for ref in refs if ref[0] in uncovered}

    def embedded_runtime(self) -> EmbeddedRuntime:
        """Return what this runtime lends the dashboard API it serves."""
        return EmbeddedRuntime(
            knowledge_refresh_scheduler=self.knowledge_refresh_scheduler,
            agent_reply_memberships=self.agent_reply_memberships,
            refresh_agent_reply_memberships_when_needed=self.refresh_agent_reply_memberships_when_needed,
            response_admission_gate=self.response_admission_gate,
            budget_monitor=self.budgets,
            scheduled_tasks=self.scheduled_tasks,
            thread_export_runner=self._thread_export_runner,
            leave_matrix_room=self.leave_matrix_room,
            agent_bot=lambda agent_name: self.agent_bots.get(agent_name),
            agent_is_disabled=self.fleet.is_disabled,
            active_calls=self.active_call_identities,
            active_script_runs=self._script_runtime.active_runs,
            config_reload_status=lambda: self.config_reload.status,
            agent_cli_registry=self.agent_cli_registry,
            script_broker=self._script_runtime.broker,
            workflow_engine=self._workflow_runtime.engine,
            script_worker_keepalive=self._script_runtime.touch_live_workers,
            call_transcripts=self._call_transcripts_runtime.service,
            agent_call_room=self._call_transcripts_runtime.agent_call_room,
            reactive_triggers=self.reactive_triggers,
            reminders=self._reminders,
            active_config=lambda: self.config,
            validate_config_change=self.config_reload.validate_matrix_sync_mode,
            owner_client=lambda: self.running_entity_client(ROUTER_AGENT_NAME),
            activity_store=None if self._activity is None else self._activity.store,
            redacted_event_ids=self._audit_redactions,
        )

    async def _reply_delivery_open(self, entity_name: str, reply_id: str, delivery_id: str) -> bool:
        return await self.event_journal_store().reply_delivery_open(entity_name, reply_id, delivery_id)

    def event_journal_store(self) -> EventJournalStore:
        """Return the one journal store every bot in this process borrows.

        One database holds every principal, so opening it per bot bought
        nothing and cost a connection pool each: on PostgreSQL that multiplies
        connections by the number of configured entities until the server
        refuses them, and on SQLite it moves write contention off an in-process
        queue and onto the file lock. Bots borrow this and do not close it.
        """
        if self._open_journal is None:
            self._open_journal = open_event_journal(
                self.config.event_journal,
                runtime_paths=self.runtime_paths,
                storage_path=self.runtime_paths.storage_root,
            )
        return self._open_journal.store

    async def _release_plugins(self) -> None:
        if self._plugin_generation is not None:
            try:
                await retire_memory(self._plugin_generation)
            finally:
                release_plugins(self._plugin_generation)
                self._plugin_generation = None

    def begin_shutdown(self) -> None:
        """Fence reloads and wake API waiters before waiting for listeners to drain."""
        self._stopping = True
        self._call_transcripts_runtime.retire_remote_speakers()
        for bot in self.agent_bots.values():
            bot.begin_call_shutdown()
        self.reactive_triggers.begin_shutdown()
        self.config_reload.begin_shutdown()
        self.workflow_engine.begin_shutdown()
        self.agent_cli_registry.begin_shutdown()

    async def stop(self) -> None:  # noqa: C901, PLR0912, PLR0915 - one ordered shutdown sequence
        """Stop all agent bots."""
        self.running = False
        if self._plugin_generation is not None and self._plugin_generation.memory is not None:
            self._plugin_generation.memory.stopping = True
        self._runtime_ready_event.clear()
        # First, so integration events that arrive from now on are refused instead of reaching stopping bots.
        integration_runtimes = self._unbind_integrations()
        bind_tool_approval_decisions(None)
        bind_interactive_answers(None)
        self.begin_shutdown()
        self.fleet.begin_process_shutdown()
        self._tool_job_runtime.begin_shutdown()
        self._skill_reviews.begin_shutdown()
        self.agent_cli_registry.close()
        # Fence or cancel worker-using owners, then wake blocked readiness waits before draining them.
        begin_primary_worker_manager_shutdown()
        # The runtime's own hooks end now; each bot's end with its stop, after its agent:stopped hooks ran.
        self._hook_lifetime.end()
        if self._runtime_shutdown_event is not None:
            self._runtime_shutdown_event.set()
        # Unbind these explicitly; the call transcript runtime unbinds in its own stop().
        self._external_trigger_runtime.unbind()
        self._computer_runtime.unbind()
        # Join startup maintenance before tearing down the runtime support it can publish.
        await run_shutdown_step("startup_maintenance", self._startup_maintenance.cancel())
        await run_shutdown_step("approval_hook_events", self._approval_hook_events.close())
        # Runners borrow bots' clients, so they end before any bot stops.
        await run_shutdown_step("scheduled_tasks", self.scheduled_tasks.stop())
        await run_shutdown_step("call_transcripts", self._call_transcripts_runtime.stop())
        # Join the maintenance producer before workflow close snapshots its tasks, even without an API to unbind.
        await run_shutdown_step("script_runtime_maintenance", self._script_runtime.cancel_maintenance())
        await run_shutdown_step("workflow_runtime", self._workflow_runtime.shutdown())
        await run_shutdown_step(
            "reactive_triggers_script_checks",
            self.reactive_triggers.stop_script_checks(drain_cleanup=False),
        )
        try:
            await run_shutdown_step("script_runtime", self._script_runtime.shutdown())
        except Exception:
            logger.exception("Background script runtime shutdown failed")
        try:
            await run_shutdown_step("tool_job_execution", self._tool_job_runtime.quiesce())
        except Exception:
            logger.exception("Background tool job runtime shutdown failed")
        finally:
            try:
                await run_shutdown_step("workflow_store", self._workflow_runtime.close_store())
            except Exception:
                logger.exception("Workflow store shutdown failed")
        await run_shutdown_step("approval_runtime", shutdown_approval_runtime())
        await run_shutdown_step("config_reload", self.config_reload.cancel())
        owner = self._mcp_catalog_change_task_owner
        await run_shutdown_step(
            "mcp_catalog_background",
            wait_for_background_tasks(5.0, owner=owner, shutdown_intent=ORDERLY_SHUTDOWN),
        )
        await run_shutdown_step(
            "dispatch_recovery_background",
            wait_for_background_tasks(
                5.0,
                owner=self.turn_recovery.task_owner,
                shutdown_intent=ORDERLY_SHUTDOWN,
            ),
        )
        for name, runtime in integration_runtimes:
            # Acknowledged deliveries still retrying after this are cancelled: the documented accepted loss.
            await run_shutdown_step(
                f"{name}_events",
                wait_for_background_tasks(5.0, owner=runtime, shutdown_intent=ORDERLY_SHUTDOWN),
            )
        for service in reversed(self._services):
            await run_shutdown_step(service.name, service.stop())
        await run_shutdown_step("skill_reviews", self._skill_reviews.stop())
        await run_shutdown_step("knowledge_refresh", self._knowledge_refresh_scheduler.shutdown())
        await run_shutdown_step("bot_start_tasks", self.fleet.cancel_retries())
        await run_shutdown_step("mcp_manager", self._stop_mcp_manager())

        fleet_shutdown = await self.fleet.stop_all()
        await run_shutdown_step("automation_continuations", self.automations.drain_continuations())
        # No bot owns the grant refresh, and after the last bot stopped no sync frame asks for another.
        await run_shutdown_step("reply_membership_refresh", self.agent_reply_membership_sync.close())
        await run_shutdown_step("plugin_lifespans", self._plugin_lifespans.stop())
        await run_shutdown_step("attachment_cleanup", wait_for_attachment_cleanup_tasks())
        # Last, because every bot borrows it: closing it earlier would pull the
        # store out from under a bot still draining its outbox.
        failures: list[BaseException] = list(fleet_shutdown.failures)

        async def release(name: str, operation: Awaitable[None]) -> None:
            results, cancellation = await run_shutdown_step(name, gather_shutdown_phase(operation))
            if cancellation is not None:
                failures.append(cancellation)
            failures.extend(result for result in results if isinstance(result, BaseException))

        if self._activity is not None:
            for unsubscribe in self._stop_activity_signals:
                unsubscribe()
            self._stop_activity_signals = ()
            activity, self._activity = self._activity, None
            await release("agent_activity", activity.stop())
        if not fleet_shutdown.owns_resources:
            try:
                await run_shutdown_step("tool_job_runtime", self._tool_job_runtime.stop())
            except Exception:
                logger.exception("Background tool job runtime shutdown failed")
            await release("plugins", self._release_plugins())
            if self._open_journal is not None:
                journal, self._open_journal = self._open_journal, None
                self._journal_held = False
                await release("event_journal", journal.close())
        await run_shutdown_step("matrix_owner_devices", self._owner_devices.close())
        if failures:
            raise failures[0]
        self.agent_reply_membership_sync.invalidate(self.config, reason="shutdown")
        logger.info("All agent bots stopped")


async def _watch_config_task(config_path: Path, orchestrator: _MultiAgentOrchestrator) -> None:
    """Watch the config file plus every file it pulls in via !include."""

    def config_source_paths() -> Iterable[Path]:
        return {config_path, *orchestrator.config_reload.watched_source_files}

    async def on_config_change() -> None:
        logger.info("Configuration file changed; queueing hot reload")
        orchestrator.config_reload.request_reload()

    await file_watcher.watch_paths(config_source_paths, on_config_change)


async def _watch_skills_task(orchestrator: _MultiAgentOrchestrator) -> None:
    """Watch skill roots for changes and clear cached skills."""
    while not orchestrator.running:  # noqa: ASYNC110
        await asyncio.sleep(0.1)

    def skill_snapshot() -> object:
        plugins = config_plugins(orchestrator.config, orchestrator.runtime_paths)
        return get_skill_snapshot(default_skill_roots(plugins.skill_roots))

    last_snapshot = await asyncio.to_thread(skill_snapshot)
    # Runs until cancelled: a supervised loop that returned would be restarted.
    while True:
        await asyncio.sleep(1.0)
        snapshot = await asyncio.to_thread(skill_snapshot)
        if snapshot != last_snapshot:
            last_snapshot = snapshot
            clear_skill_cache()
            logger.info("Skills changed; cache cleared")


async def _run_api_server(  # noqa: C901, PLR0915
    host: str,
    port: int,
    log_level: str,
    orchestrator: _MultiAgentOrchestrator,
    shutdown_requested: asyncio.Event,
    *,
    api_socket_holder: Path | None = None,
) -> None:
    """Serve the bundled dashboard/API, lending it the runtime's shared state for exactly as long as it serves."""
    from mindroom.api import main as api_main  # noqa: PLC0415
    from mindroom.api.config_lifecycle import read_app_committed_runtime_config  # noqa: PLC0415
    from mindroom.api.listener import LISTENER_SHUTDOWN_GRACE_SECONDS  # noqa: PLC0415
    from mindroom.api.plugin_origins import serve_plugin_origins  # noqa: PLC0415
    from mindroom.api.run_service import RunService  # noqa: PLC0415
    from mindroom.api.script_gateway import serve_script_gateway_listener  # noqa: PLC0415
    from mindroom.api.tailnet_ssh_gateway import serve_tailnet_ssh_gateway_listener  # noqa: PLC0415
    from mindroom.egress_broker.service import serve_egress_broker  # noqa: PLC0415

    runtime_paths = orchestrator.runtime_paths
    script_runtime = orchestrator.script_runtime
    api_server = _EmbeddedApiServerContext(host=host, port=port)
    embedded_runtime = orchestrator.embedded_runtime()
    api_main.bind_embedded_runtime(api_main.app, embedded_runtime)
    # The reader picks a running bot at each lookup, so restarts and reloads never need to withdraw it.
    bind_room_members(api_main.app, orchestrator.agent_bots)
    config = uvicorn.Config(
        api_main.app,
        host=host,
        port=port,
        log_level=log_level.lower(),
        ws="websockets-sansio",
        timeout_graceful_shutdown=LISTENER_SHUTDOWN_GRACE_SECONDS,
    )

    state = ensure_app_state(api_main.app)
    runs = state.run_service = RunService(api_main.app, runtime_paths, orchestrator.event_journal_store().api_runs)
    codex_usage = state.codex_usage
    assert codex_usage is not None
    target = MatrixHttpTarget(api_main.client_api_app, state.boot_epoch)
    holder_watcher: asyncio.Task[None] | None = None

    async def on_started(bound_host: str, bound_port: int) -> None:
        nonlocal holder_watcher
        gateway_url = await optional_script_gateway_url(runtime_paths, host=bound_host, port=bound_port)
        script_runtime.bind_api(gateway_url)
        orchestrator.matrix_http_target = target
        if borrowed is not None:
            # The watcher sets should_exit directly, so only schedule it once binding succeeds.
            # Older Uvicorn skips lifespan shutdown if should_exit is set when startup returns.
            holder_watcher = asyncio.create_task(
                server.watch_api_socket_holder(borrowed.lease),
                name="api_socket_holder_watch",
            )

    async def start_runs() -> None:
        await orchestrator.wait_until_runtime_ready()
        await runs.start()

    async def drain_api(stop_grace: asyncio.Event | None = None) -> None:
        orchestrator.matrix_http_target = None
        await cancel_logged_task(starting_runs)
        draining = target.drain(timeout_seconds=_MATRIX_HTTP_DRAIN_SECONDS, stop_grace=stop_grace)
        await asyncio.gather(runs.close(), draining)

    server = _SignalAwareUvicornServer(config, shutdown_requested, on_started=on_started, on_stopping=drain_api)
    logger.info("embedded_api_server_starting", **api_server.log_context())
    borrowed = None
    stack = ExitStack()
    try:
        if api_socket_holder is not None:
            try:
                borrowed = stack.enter_context(borrow_listening_sockets(api_socket_holder, api_host=host))
            except OSError as exc:
                _raise_embedded_api_server_exit(
                    api_server,
                    reason=f"cannot borrow listeners from {api_socket_holder}",
                    cause=exc,
                )
        try:
            async with (
                # The broker reads the API's committed config, so service edits apply without a restart.
                serve_egress_broker(
                    runtime_paths,
                    config_provider=lambda: read_app_committed_runtime_config(api_main.app)[0],
                ),
                serve_script_gateway_listener(
                    runtime_paths,
                    host=host,
                    broker=script_runtime.broker,
                    log_level=log_level,
                    agent_cli_registry=orchestrator.agent_cli_registry,
                    workflow_engine=embedded_runtime.workflow_engine,
                    stop_event=shutdown_requested,
                ),
                serve_plugin_origins(
                    runtime_paths,
                    host=host,
                    api_port=port,
                    api_app=api_main.app,
                    log_level=log_level,
                    stop_event=shutdown_requested,
                ),
                serve_tailnet_ssh_gateway_listener(
                    runtime_paths,
                    host=host,
                    api_port=port,
                    api_app=api_main.app,
                    log_level=log_level,
                    stop_event=shutdown_requested,
                ),
            ):
                starting_runs = create_logged_task(
                    start_runs(),
                    name="start_api_runs",
                    failure_message="API run recovery failed",
                )
                try:
                    if borrowed is not None:
                        await server.serve(sockets=borrowed.sockets)
                    else:
                        await server.serve()
                finally:
                    # An aborted serve may not reach Uvicorn's shutdown hook. A finished drain is a no-op here.
                    await drain_api()
        except SystemExit as exc:
            _raise_embedded_api_server_exit(api_server, reason="server.serve() raised SystemExit", cause=exc)
    finally:
        try:
            try:
                if holder_watcher is not None:
                    holder_watcher.cancel()
                    await asyncio.gather(holder_watcher, return_exceptions=True)
            finally:
                stack.close()
        finally:
            try:
                # Both carriers have stopped accepting requests. Join storage work before unpinning.
                await run_coroutine_until_complete(codex_usage.close())
            finally:
                # The grace deadline can cancel the drain's waiter. Still withdraw all borrowed bindings.
                await script_runtime.unbind_api()
                state.run_service = None
                unbind_room_members(api_main.app)
                api_main.unbind_embedded_runtime(api_main.app)
                clear_api_server_address()
    shutdown_expected = shutdown_requested.is_set()
    logger.info(
        "embedded_api_server_serve_returned",
        **api_server.log_context(),
        shutdown_expected=shutdown_expected,
        server_should_exit=server.should_exit,
        server_force_exit=server.force_exit,
        received_signal=server.received_signal_name,
    )
    if not shutdown_expected:
        _raise_embedded_api_server_exit(
            api_server,
            reason="server.serve() returned while application shutdown was not requested",
        )


async def _run_auxiliary_task_forever(task_name: str, operation: Callable[[], Awaitable[None]]) -> None:
    """Run one non-critical background task, restarting it whenever it exits or crashes, until cancelled."""
    loop = SupervisedLoop(task_name, operation)
    loop.start()
    try:
        await asyncio.Event().wait()
    finally:
        await loop.stop()


async def _wait_for_runtime_completion(
    *,
    orchestrator_task: asyncio.Task[None],
    shutdown_wait_task: asyncio.Task[bool],
    api_task: asyncio.Task[None] | None,
    shutdown_requested: asyncio.Event,
    api_server: _EmbeddedApiServerContext,
) -> None:
    """Wait until the orchestrator, API server, or shutdown signal ends the run."""
    monitored_tasks: set[asyncio.Task] = {orchestrator_task, shutdown_wait_task}
    if api_task is not None:
        monitored_tasks.add(api_task)
    done, _pending = await asyncio.wait(monitored_tasks, return_when=asyncio.FIRST_COMPLETED)
    logger.info(
        "runtime_completion_detected",
        completed_tasks=sorted(task.get_name() for task in done),
        orchestrator_done=orchestrator_task in done,
        api_done=api_task in done if api_task is not None else False,
        shutdown_requested_done=shutdown_wait_task in done,
        shutdown_requested=shutdown_requested.is_set(),
    )
    await _consume_completed_runtime_tasks(
        done,
        orchestrator_task=orchestrator_task,
        shutdown_wait_task=shutdown_wait_task,
        api_task=api_task,
        shutdown_requested=shutdown_requested,
    )

    if shutdown_wait_task in done:
        logger.info("application_shutdown_requested")
        if api_task is not None and api_task not in done:
            await _await_api_task_graceful_shutdown(
                api_task,
                orchestrator_task=orchestrator_task,
                shutdown_wait_task=shutdown_wait_task,
                shutdown_requested=shutdown_requested,
                api_server=api_server,
            )


async def _consume_completed_runtime_tasks(
    done: set[asyncio.Task],
    *,
    orchestrator_task: asyncio.Task[None],
    shutdown_wait_task: asyncio.Task[bool],
    api_task: asyncio.Task[None] | None,
    shutdown_requested: asyncio.Event,
) -> None:
    """Consume completed runtime tasks and raise the first non-cancellation failure, which `_run_runtime` logs.

    The API task raises by itself when it returns while no shutdown was requested, so only the orchestrator's is checked.
    """
    failure: Exception | None = None
    for task in (orchestrator_task, api_task, shutdown_wait_task):
        if task is None or task not in done:
            continue
        try:
            task_name = task.get_name()
            await task
            if task is orchestrator_task:
                if shutdown_requested.is_set():
                    logger.info(
                        "orchestrator_task_completed_after_shutdown_request",
                        task_name=task_name,
                    )
                    continue
                msg = "MindRoom orchestrator exited unexpectedly"
                raise RuntimeError(msg)  # noqa: TRY301 - handled below like a failed task's own error
            logger.info(
                "runtime_task_completed",
                task_name=task_name,
                shutdown_requested=shutdown_requested.is_set(),
            )
            continue
        except asyncio.CancelledError:
            logger.info("runtime_task_cancelled", task_name=task.get_name())
            continue
        except Exception as exc:
            if failure is None:
                failure = exc
            else:
                # Only the first failure is raised, so a second one is reported here or never.
                logger.exception("runtime_task_failed", task_name=task.get_name())
    if failure is not None:
        raise failure


async def _await_api_task_graceful_shutdown(
    api_task: asyncio.Task[None],
    *,
    orchestrator_task: asyncio.Task[None],
    shutdown_wait_task: asyncio.Task[bool],
    shutdown_requested: asyncio.Event,
    api_server: _EmbeddedApiServerContext,
) -> None:
    """Give Uvicorn a bounded window to run FastAPI lifespan shutdown, and cancel the server once it ends."""
    grace_deadline = time.monotonic() + _EMBEDDED_API_SHUTDOWN_GRACE_SECONDS
    monitored_tasks: set[asyncio.Task] = {api_task, orchestrator_task}
    try:
        while (timeout_seconds := grace_deadline - time.monotonic()) > 0:
            done, _pending = await asyncio.wait(
                monitored_tasks,
                timeout=timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                break
            await _consume_completed_runtime_tasks(
                done,
                orchestrator_task=orchestrator_task,
                shutdown_wait_task=shutdown_wait_task,
                api_task=api_task,
                shutdown_requested=shutdown_requested,
            )
            if api_task in done:
                return
            monitored_tasks.difference_update(done)

        logger.warning(
            "embedded_api_server_shutdown_timeout",
            **api_server.log_context(),
            timeout_seconds=_EMBEDDED_API_SHUTDOWN_GRACE_SECONDS,
        )
    finally:
        # However the window ends, by timeout, failure, or cancellation, runtime cleanup must not open a second one.
        await _cancel_task_if_pending(api_task)


async def _cancel_task_if_pending(task: asyncio.Task | None) -> None:
    """Cancel and await one task only when it is still pending."""
    if task is None or task.done():
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


async def _finish_runtime_shutdown(
    *,
    shutdown_wait_task: asyncio.Task[bool] | None,
    api_task: asyncio.Task[None] | None,
    orchestrator_task: asyncio.Task[None] | None,
    auxiliary_tasks: list[asyncio.Task],
    orchestrator: _MultiAgentOrchestrator | None,
    stall_detector: EventLoopStallDetector | None,
) -> None:
    """Finish one runtime cleanup sequence without duplicating partial teardown."""
    if orchestrator is not None:
        orchestrator.begin_shutdown()
    await _cancel_task_if_pending(shutdown_wait_task)
    if api_task is not None:
        # Every exit has set shutdown_requested, which stops the server, so a failed run's API gets a signal's window.
        await asyncio.wait({api_task}, timeout=_EMBEDDED_API_SHUTDOWN_GRACE_SECONDS)
    await _cancel_task_if_pending(api_task)
    try:
        try:
            await _cancel_task_if_pending(orchestrator_task)
        finally:
            if orchestrator is not None:
                await orchestrator.stop()
    finally:
        for task in auxiliary_tasks:
            task.cancel()
        # Auxiliary tasks are non-critical and log their own failures, so none may skip the remaining cleanup
        # or replace the error that ended the runtime.
        await asyncio.gather(*auxiliary_tasks, return_exceptions=True)
        if stall_detector is not None:
            stall_detector.stop()
        reset_matrix_sync_health()
        reset_runtime_state()
        await run_blocking_until_complete(shutdown_primary_worker_manager)
        await run_process_shutdown_closers()
        await aclose_model_http_client()


async def _wait_for_runtime_shutdown_cleanup(
    cleanup_task: asyncio.Task[None],
    *,
    shutdown_was_requested: bool,
) -> None:
    """Wait for cleanup while preserving caller cancellation semantics."""
    while True:
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            if cleanup_task.done():
                await cleanup_task
                return
            if not shutdown_was_requested:
                cleanup_task.cancel()
                try:
                    await cleanup_task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    logger.exception("Runtime cleanup failed while propagating caller cancellation")
                raise
            # Once orderly shutdown starts, later cancellation is duplicate
            # shutdown pressure; cleanup must finish before main returns.
            logger.info("Ignoring repeated signal cancellation during runtime cleanup")
        else:
            return


async def _watch_event_journal(
    orchestrator: _MultiAgentOrchestrator,
    shutdown_requested: asyncio.Event,
    journal_lost: asyncio.Event,
) -> None:
    """Stop the runtime once it lost its event journal's lock session or one of the journal's connections.

    Another runtime could take over a journal whose lock lapsed, and a lost connection never reconnects.
    """
    while not shutdown_requested.is_set():
        await asyncio.sleep(_EVENT_JOURNAL_CHECK_SECONDS)
        if not await orchestrator.event_journal_still_usable():
            logger.error("event_journal_lost")
            journal_lost.set()
            shutdown_requested.set()
            return


def _start_auxiliary_tasks(
    orchestrator: _MultiAgentOrchestrator,
    runtime_paths: RuntimePaths,
    shutdown_requested: asyncio.Event,
    journal_lost: asyncio.Event,
) -> list[asyncio.Task]:
    """Start the non-critical background tasks that run beside the orchestrator."""
    # First, so an invalid heap task interval fails before any task exists that shutdown could not cancel.
    heap_tasks = start_heap_tasks(runtime_paths, runtime_ready=orchestrator.wait_until_runtime_ready)
    auxiliary_specs = [
        (
            "config watcher",
            lambda: _watch_config_task(orchestrator.runtime_paths.config_path, orchestrator),
            "config_watcher_supervisor",
        ),
        (
            "plugins watcher",
            lambda: watch_plugins_task(orchestrator, shutdown_requested=shutdown_requested),
            "plugins_watcher_supervisor",
        ),
        ("skills watcher", lambda: _watch_skills_task(orchestrator), "skills_watcher_supervisor"),
    ]
    tasks = [
        asyncio.create_task(
            _run_auxiliary_task_forever(task_name, operation),
            name=supervisor_name,
        )
        for task_name, operation, supervisor_name in auxiliary_specs
    ]
    journal_watch = _watch_event_journal(orchestrator, shutdown_requested, journal_lost)
    tasks.append(create_background_task(journal_watch, name="event_journal_watch"))
    if not orchestrator.no_matrix:
        # The heartbeat ends by itself for unpaired or rejected installs, so it must not be restarted;
        # create_background_task logs an unexpected failure as soon as it happens.
        tasks += [
            create_background_task(run_provisioning_heartbeat(runtime_paths), name="provisioning_heartbeat"),
            create_background_task(orchestrator.publish_desktop_shares(), name="desktop_pairing_shares"),
        ]
    return [*tasks, *heap_tasks]


async def main(
    log_level: str,
    runtime_paths: RuntimePaths,
    *,
    api: bool = True,
    api_port: int = 8765,
    api_host: str = "0.0.0.0",  # noqa: S104
    api_socket_holder: Path | None = None,
    no_matrix: bool = False,
) -> None:
    """Main entry point for the multi-agent bot system; one runtime per storage root.

    Two runtimes on one storage root would both answer every message and take
    each other's replies over, so the second refuses to start.
    """
    # The lock creates tracking/runtime.lock, so refuse incompatible storage before even taking it.
    initial_statuses = await run_blocking_until_complete(check_storage_format, runtime_paths)
    runtime_lock = try_exclusive_file_lock(tracking_dir(runtime_paths) / "runtime.lock")
    if runtime_lock is None:
        msg = f"Another MindRoom is already running with the storage at {runtime_paths.storage_root}"
        raise PermanentStartupError(msg)
    try:
        if no_matrix:
            require_offline_storage(runtime_paths)
        await _run_runtime(
            log_level,
            runtime_paths,
            initial_statuses=initial_statuses,
            api=api,
            api_port=api_port,
            api_host=api_host,
            api_socket_holder=api_socket_holder,
            no_matrix=no_matrix,
        )
    finally:
        try:
            await aclose_tool_call_logs(runtime_paths.storage_root)
        finally:
            release_file_lock(runtime_lock)


async def _run_runtime(  # noqa: C901, PLR0915
    log_level: str,
    runtime_paths: RuntimePaths,
    *,
    initial_statuses: tuple[VolumeFormatStatus, ...],
    api: bool,
    api_port: int,
    api_host: str,
    api_socket_holder: Path | None = None,
    no_matrix: bool,
) -> None:
    """Run the multi-agent bot system until it stops."""
    orchestrator: _MultiAgentOrchestrator | None = None
    auxiliary_tasks: list[asyncio.Task] = []
    shutdown_requested = asyncio.Event()
    journal_lost = asyncio.Event()
    poisoned_session_agent: str | None = None
    api_server = _EmbeddedApiServerContext(host=api_host, port=api_port)
    orchestrator_task: asyncio.Task[None] | None = None
    shutdown_wait_task: asyncio.Task[bool] | None = None
    api_task: asyncio.Task[None] | None = None
    stall_detector: EventLoopStallDetector | None = None
    runtime_lifetime = AsyncExitStack()

    def request_poisoned_session_shutdown(agent_name: str) -> None:
        nonlocal poisoned_session_agent
        if poisoned_session_agent is None and not shutdown_requested.is_set():
            logger.error("matrix_session_poisoned", agent=agent_name)
            poisoned_session_agent = agent_name
            shutdown_requested.set()

    async def wait_for_shutdown_request(orchestrator: _MultiAgentOrchestrator) -> bool:
        requested = await shutdown_requested.wait()
        # Close admission before the runtime monitor can wait for the embedded API to drain.
        orchestrator.begin_shutdown()
        return requested

    try:
        await runtime_lifetime.enter_async_context(runtime_http_pool.connections())
        # Drop any stale worker manager before startup work builds the active runtime.
        reset_primary_worker_manager()

        # Configure logging before any background tasks or account setup begin.
        setup_logging(level=log_level, runtime_paths=runtime_paths)

        shorten_gil_switch_interval()
        stall_detector = start_event_loop_stall_detector(runtime_paths)
        # Deferred: the broker loads h11 and its TLS stack.
        from mindroom.egress_broker.service import turn_off_unusable_default_broker  # noqa: PLC0415

        runtime_paths = turn_off_unusable_default_broker(runtime_paths, api=api)

        startup_config: Config | None = None

        # Relocation and database conversion can take minutes. Answer health probes without opening readiness.
        with ExitStack() as probes:

            def start_probes() -> None:
                probes.enter_context(
                    serve_startup_probes(
                        api_host,
                        api_port,
                        detail="Preparing runtime storage",
                        socket_holder=api_socket_holder,
                    ),
                )

            async def before_conversion() -> None:
                nonlocal startup_config
                startup_config = await load_startup_config(runtime_paths, api_enabled=api)
                # Legacy store preparation can already use this embedder.
                publish_embedder_health_config(startup_config, new_lifetime=True)
                try:
                    pin_database_settings(startup_config, runtime_paths)
                except ValueError as exc:
                    raise PermanentStartupError(str(exc)) from exc
                runtime_lifetime.callback(clear_pinned_database_settings, runtime_paths)

            completed_conversations: set[Path] = set()
            pre_blockers = await prepare_runtime_storage(
                runtime_paths,
                start_probes=start_probes if api else None,
                before_conversion=before_conversion,
                initial_statuses=initial_statuses,
                completed_conversations=completed_conversations,
            )
            if startup_config is None:
                raise agent_state_prerequisites_error(pre_blockers)  # noqa: TRY301 - keep the startup failure inside runtime cleanup.
            post_blockers = await prepare_configured_storage(
                runtime_paths,
                startup_config,
                initial_statuses=initial_statuses,
                completed_conversations=completed_conversations,
            )
            completed_conversations.clear()

            logger.info("Starting orchestrator...")
            orchestrator = _MultiAgentOrchestrator(
                runtime_paths=runtime_paths,
                config=startup_config,
                api_enabled=api,
                on_session_poisoned=request_poisoned_session_shutdown,
                shutdown_requested=shutdown_requested,
                no_matrix=no_matrix,
            )
            # Hold the journal and finish its legacy imports before serving API requests or starting bots.
            blockers = [*pre_blockers, *post_blockers]
            await orchestrator._bind_event_journal(blockers=blockers)
            await run_blocking_until_complete(
                partial(finalize_storage_format, runtime_paths, blockers=blockers, initial_statuses=initial_statuses),
            )
        # Before the config watcher starts, so it covers every included file while startup waits.
        orchestrator.config_reload.record_load_sources(startup_config.source_files, loaded=True)
        config_reload = orchestrator.config_reload
        # Bound before the API and the bots start, and kept until the worker manager has shut down; a reload that
        # is still applying, or failed partway, never reaches a worker launch. Until startup records its config as
        # applied, workers launch from the config it loaded, which no older config precedes.
        runtime_lifetime.enter_context(
            bind_worker_launch_config_source(lambda: config_reload.fully_applied_config or startup_config),
        )
        # The API may serve sandboxed calls while startup is still waiting for Matrix.
        orchestrator._tool_job_runtime.publish_authorizer()
        runtime_lifetime.callback(orchestrator._tool_job_runtime.release_instance)
        set_runtime_starting()
        auxiliary_tasks.extend(
            _start_auxiliary_tasks(orchestrator, runtime_paths, shutdown_requested, journal_lost),
        )
        if api:
            api_task = asyncio.create_task(
                _run_api_server(
                    api_host,
                    api_port,
                    log_level,
                    orchestrator,
                    shutdown_requested,
                    api_socket_holder=api_socket_holder,
                ),
                name="api_server",
            )
        elif egress_broker_enabled(runtime_paths):
            logger.warning(
                "egress_broker_not_started",
                reason="the egress broker runs with the embedded API server, which is disabled",
            )

        orchestrator_task = asyncio.create_task(orchestrator.start(), name="orchestrator")
        shutdown_wait_task = asyncio.create_task(
            wait_for_shutdown_request(orchestrator),
            name="application_shutdown_wait",
        )
        await _wait_for_runtime_completion(
            orchestrator_task=orchestrator_task,
            shutdown_wait_task=shutdown_wait_task,
            api_task=api_task,
            shutdown_requested=shutdown_requested,
            api_server=api_server,
        )

    except asyncio.CancelledError:
        if not shutdown_requested.is_set():
            raise
        # After an explicit shutdown request, cancellation is shutdown pressure
        # rather than caller cancellation and must not bypass orderly cleanup.
        logger.info("Ignoring duplicate signal cancellation during requested shutdown")
    except KeyboardInterrupt:
        shutdown_requested.set()
        logger.info("Multi-agent bot system stopped by user")
    except PermanentStartupError as exc:
        shutdown_requested.set()
        logger.error("MindRoom startup failed", error=str(exc))  # noqa: TRY400
        raise
    except Exception:
        shutdown_requested.set()
        logger.exception("Error in MindRoom runtime")
        raise
    finally:
        shutdown_was_requested = shutdown_requested.is_set()
        shutdown_requested.set()
        cleanup_task = asyncio.create_task(
            _finish_runtime_shutdown(
                shutdown_wait_task=shutdown_wait_task,
                api_task=api_task,
                orchestrator_task=orchestrator_task,
                auxiliary_tasks=auxiliary_tasks,
                orchestrator=orchestrator,
                stall_detector=stall_detector,
            ),
            name="runtime_shutdown",
        )
        try:
            await _wait_for_runtime_shutdown_cleanup(
                cleanup_task,
                shutdown_was_requested=shutdown_was_requested,
            )
        finally:
            await run_coroutine_until_complete(runtime_lifetime.aclose())
    if journal_lost.is_set():
        # Exiting with a failure lets a supervisor that restarts only on failure bring the runtime back.
        msg = "MindRoom stopped because it lost its event journal's lock session or one of its database connections"
        raise EventJournalLostError(msg)
    if poisoned_session_agent is not None:
        # A failure exit lets a supervisor restart the runtime with a fresh Matrix session.
        msg = f"MindRoom stopped because {poisoned_session_agent}'s Matrix durable sync session was poisoned"
        raise MatrixSessionPoisonedError(msg)
