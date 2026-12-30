"""What one dashboard API app holds: its own state, and what the runtime it serves lends it."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from mindroom.logging_config import get_logger

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import httpx
    import nio
    from fastapi import FastAPI

    from mindroom.agent_activity.store import ActivityStore
    from mindroom.agent_activity.visibility import RedactionReader
    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.api.auth import ApiAuthState
    from mindroom.api.client_sessions import ClientSessionStore
    from mindroom.api.composer import ComposerLimiter
    from mindroom.api.computers import ComputerRuntime
    from mindroom.api.config_lifecycle import ApiState
    from mindroom.api.dictation import DictationLimiter
    from mindroom.api.mcp_gateway import GatewayRuntime
    from mindroom.api.recall import RecallLimiter
    from mindroom.api.run_service import RunService
    from mindroom.api.usage_export import UsageExportRunner
    from mindroom.bot import AgentBot
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.call_transcripts.service import AgentCallRoom, CallTranscriptService
    from mindroom.config.main import Config
    from mindroom.config.reload_status import ConfigReloadStatus
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.matrix.history_visibility import RoomHistory
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.reactive_triggers.service import ReactiveTriggerService
    from mindroom.reminders.runtime import ReminderRuntimeService
    from mindroom.response_activity import ActiveResponseIdentity, ActiveScriptRunInfo
    from mindroom.response_admission import ResponseAdmissionGate
    from mindroom.scheduling.runtime import ScheduledTaskRuntime
    from mindroom.script_runs.broker import ScriptToolBroker
    from mindroom.tailnet_ssh.links import GatewayStatus
    from mindroom.thread_export.workspace_sync import WorkspaceThreadExportRunner
    from mindroom.usage.codex_connections import CodexUsageReader
    from mindroom.worker_computer.sessions import ComputerSessionStore
    from mindroom.workers.backend import WorkerBackend
    from mindroom.workflow_runs.engine import WorkflowEngine

__all__ = [
    "EmbeddedRuntime",
    "ExternalTriggerRuntime",
    "app_state",
    "ensure_app_state",
    "notify_reactive_event_loop",
    "share_app_state",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class EmbeddedRuntime:
    """What `mindroom run` lends the dashboard API it serves: bound once before the server starts, cleared once it stops.

    Values that change while the runtime runs are callables into their owners, never copies.
    """

    knowledge_refresh_scheduler: KnowledgeRefreshScheduler
    agent_reply_memberships: AgentReplyMembershipIndex
    # Brings those grants current for an access check through the runtime's one refresh, refreshing only when needed.
    refresh_agent_reply_memberships_when_needed: Callable[[], Awaitable[None]]
    response_admission_gate: ResponseAdmissionGate
    budget_monitor: BudgetMonitor
    # The scheduled-task owner, whose bots back schedule edits the router may not write.
    scheduled_tasks: ScheduledTaskRuntime
    thread_export_runner: WorkspaceThreadExportRunner
    leave_matrix_room: Callable[[str, str], Awaitable[bool]]
    # The current bot of a configured agent, running or not, for contact changes made on the Connections page.
    agent_bot: Callable[[str], AgentBot | None]
    # True only when the fleet stopped retrying an entity's startup until its config changes.
    agent_is_disabled: Callable[[str], bool]
    active_calls: Callable[[], list[ActiveResponseIdentity]]
    active_script_runs: Callable[[], Awaitable[list[ActiveScriptRunInfo]]]
    config_reload_status: Callable[[], ConfigReloadStatus]
    agent_cli_registry: TurnToolRegistry
    script_broker: ScriptToolBroker
    workflow_engine: WorkflowEngine
    script_worker_keepalive: Callable[[WorkerBackend], None]
    # The call transcript service while `calls.transcripts.enabled` is on, the same one each time; None while off.
    call_transcripts: Callable[[], CallTranscriptService | None]
    # A room as the agent answering calls in it reads it, with that agent's call there; None if no agent answers there.
    agent_call_room: Callable[[str], AgentCallRoom | None]
    reactive_triggers: ReactiveTriggerService
    reminders: ReminderRuntimeService
    # The orchestrator's published config can differ from the API's last parsed file.
    active_config: Callable[[], Config] | None = None
    # A valid file can still be incompatible with the retained Matrix stores.
    rejects_sync_mode: Callable[[Config], bool] | None = None
    owner_client: Callable[[], nio.AsyncClient | None] | None = None
    activity_store: ActivityStore | None = None
    redacted_event_ids: RedactionReader | None = None


@dataclass(frozen=True)
class ExternalTriggerRuntime:
    """Runtime objects needed to deliver accepted external triggers, bound per published config generation."""

    # The running bot of a trigger's target entity, None while it does not run.
    # It posts the trigger it answers, under its own run phase and the runtime's admission gate.
    target_bot: Callable[[str], AgentBot | None]
    config_generation: int
    # Optional callback to wake the reactive trigger delivery loop after durable event-source enqueue.
    on_reactive_event: Callable[[], None] | None = None


@dataclass
class _MindroomAppState:
    """Single typed namespace for FastAPI ``app.state`` attributes used across the API."""

    boot_epoch: str = field(default_factory=lambda: f"ep_{secrets.token_hex(16)}")
    api_state: ApiState | None = None
    # The auth clients of the runtime the app last authenticated a request for.
    api_auth_state: ApiAuthState | None = None
    # What `mindroom run` lends this app while it serves it; read through `runtime`.
    embedded: EmbeddedRuntime | None = None
    # Rebound per published config generation, or as integrations start and stop.
    external_trigger_runtime: ExternalTriggerRuntime | None = None
    computer_runtime: ComputerRuntime | None = None
    # Each bound integration's runtime by integration name; the integration's own routes read its entry.
    integration_runtimes: dict[str, object] = field(default_factory=dict)
    # The runtime's registry for the primary app, and the gateway listener app's own binding of the same registry.
    agent_cli_registry: TurnToolRegistry | None = None
    agent_cli_gateway: bool = False
    run_service: RunService | None = None
    openai_responses: set[ActiveResponseIdentity] = field(default_factory=set)
    mcp_gateway_runtime: GatewayRuntime | None = None
    computer_sessions: ComputerSessionStore | None = None
    # The tailnet SSH gateway's last report, held while its listener serves; None while tailnet SSH is off.
    tailnet_ssh_status: GatewayStatus | None = None
    client_sessions: ClientSessionStore | None = None
    connections_sessions: ClientSessionStore | None = None
    # Bound while `mindroom run` serves this app; plugin routes read live room membership through it, each joined
    # user with their display name in the room, and read a room's state, whether it is a direct message, and where a
    # member's view of its history begins, None once that member is not joined.
    room_members: Callable[[str], Awaitable[Mapping[str, str | None]]] | None = None
    room_members_for_listing: Callable[[str], Awaitable[Mapping[str, str | None]]] | None = None
    room_state: Callable[[str], Awaitable[RoomStateSnapshot]] | None = None
    room_power_state: Callable[[str], Awaitable[RoomStateSnapshot]] | None = None
    room_direct: Callable[[str], Awaitable[bool]] | None = None
    room_history: Callable[[str, str], Awaitable[RoomHistory | None]] | None = None
    # The runtime's live bots, among which plugin routes pick a room's steward and poster.
    room_bots: Mapping[str, AgentBot] | None = None
    usage_export_runner: UsageExportRunner | None = None
    codex_usage: CodexUsageReader | None = None
    dictation_http_client: httpx.AsyncClient | None = None
    dictation_limiter: DictationLimiter | None = None
    composer_limiter: ComposerLimiter | None = None
    recall_limiter: RecallLimiter | None = None

    @property
    def runtime(self) -> EmbeddedRuntime:
        """Return what `mindroom run` lent this app; the app serves only inside `mindroom run`, which binds it first."""
        if self.embedded is None:
            msg = "The dashboard API serves only inside `mindroom run`"
            raise RuntimeError(msg)
        return self.embedded


def ensure_app_state(api_app: FastAPI) -> _MindroomAppState:
    """Bind (or return) the :class:`_MindroomAppState` for ``api_app``."""
    existing = getattr(api_app.state, "mindroom_app_state", None)
    if isinstance(existing, _MindroomAppState):
        return existing
    state = _MindroomAppState()
    api_app.state.mindroom_app_state = state
    return state


def share_app_state(source: FastAPI, target: FastAPI) -> None:
    """Use the same live state for both views of the API."""
    target.state.mindroom_app_state = ensure_app_state(source)


def app_state(api_app: FastAPI) -> _MindroomAppState:
    """Return the :class:`_MindroomAppState` bound to ``api_app``."""
    state = getattr(api_app.state, "mindroom_app_state", None)
    if not isinstance(state, _MindroomAppState):
        msg = "MindRoom app state is not initialized"
        raise TypeError(msg)
    return state


def notify_reactive_event_loop(api_app: FastAPI, **context: object) -> None:
    """Best-effort wake of the reactive trigger delivery loop bound on ``api_app``."""
    runtime = app_state(api_app).external_trigger_runtime
    if runtime is None or runtime.on_reactive_event is None:
        return
    try:
        runtime.on_reactive_event()
    except Exception:
        logger.warning("Failed to notify reactive trigger loop", **context, exc_info=True)
