"""Shared runtime context and support helpers for tool calls."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar
from uuid import uuid4

from mindroom.ai_policy import AIPolicyScope, current_ai_policy_scope
from mindroom.attachments.ids import unique_attachment_ids
from mindroom.hooks.context import CustomEventContext, HookBindings, HookContextSupport, MessageEnvelope
from mindroom.hooks.execution import emit, judgment_observation
from mindroom.hooks.types import validate_event_name
from mindroom.judgment.observation import bind_judgment_observer
from mindroom.llm.request_context import current_llm_request_log_context, current_logging_config_provider
from mindroom.logging_config import get_logger
from mindroom.message_target import MessageTarget
from mindroom.tool_system.context_bound_streams import context_bound_async_stream
from mindroom.tool_system.context_scope import (
    current_tool_call,
    detached_requester_context,
    get_detached_requester_context,
    get_tool_runtime_context,
)
from mindroom.tool_system.context_scope import tool_runtime_context as _bind_tool_runtime_context
from mindroom.tool_system.plugins import ConfigPlugins, config_plugins
from mindroom.tool_system.worker_routing import (
    bind_detached_execution_identity,
    build_tool_execution_identity,
    detached_execution_identity,
)
from mindroom.turn_restrictions import TurnRestrictions

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager
    from pathlib import Path

    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.budgets.monitor import BudgetMonitor
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delegation.state import SubagentPersona
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.history.types import HistoryScope
    from mindroom.llm.runs import RunRequirement
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.identity import MatrixID
    from mindroom.matrix.relation_lookup import RelationLookup
    from mindroom.matrix.runtime_media import RuntimeEncryptedMediaAttachment
    from mindroom.memory.contracts import MemoryExposure
    from mindroom.response_turn import PausedAttempt
    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.tool_jobs.detached import DetachedJobTurn
    from mindroom.tool_jobs.runtime import JobSpec, ToolJobRuntime
    from mindroom.tool_system.invocation import ToolCall
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity
    from mindroom.workers.models import WorkerReadyProgress
    from mindroom.workflow_runs.engine import WorkflowEngine
    from mindroom.workflow_runs.limits import WorkflowLimits
    from mindroom.workflow_runs.models import WorkflowRun
    from mindroom.workflow_runs.store import WorkflowRunStore

__all__ = [
    "CallOutputStream",
    "DetachedRequesterContext",
    "DetachedToolRuntime",
    "HeadlessWorkflowHost",
    "ToolExecutionContext",
    "ToolRuntimeContext",
    "ToolRuntimeSupport",
    "WorkerProgressEvent",
    "WorkerProgressPump",
    "WorkflowResume",
    "append_tool_runtime_attachment_id",
    "attachment_id_available_in_tool_runtime_context",
    "call_progress_sink_scope",
    "current_execution_identity",
    "current_plugins",
    "custom_event_scope",
    "detached_authority_scope",
    "detached_judgment_observation",
    "detached_tool_scope",
    "emit_custom_event",
    "get_call_output_stream",
    "get_call_progress_sink",
    "get_tool_runtime_media_attachment",
    "get_worker_progress_pump",
    "list_tool_runtime_attachment_ids",
    "live_config_context",
    "live_plugins",
    "live_runtime_config",
    "logging_runtime_config",
    "member_tool_scope",
    "note_call_cancelled_never_ran",
    "note_call_refusal",
    "payload_logging_vetoed",
    "register_tool_runtime_media_attachment",
    "require_tool_runtime_context",
    "retained_runtime_attachment_ids",
    "scope_hook_context_kwargs",
    "scope_workspace_root",
    "tool_execution_scope",
    "tool_runtime_context",
    "tool_runtime_model_context",
    "with_derived_turn_restrictions",
    "worker_progress_pump_scope",
]

logger = get_logger(__name__)
_StreamChunk = TypeVar("_StreamChunk")


type WorkflowResume = Callable[[WorkflowEngine, DetachedToolRuntime, str], Awaitable[WorkflowRun]]


@dataclass(frozen=True, slots=True)
class HeadlessWorkflowHost:
    """The lead and call-owned workflow executor bound to a single headless send."""

    lead: ToolExecutionIdentity
    correlation_id: str
    execute: Callable[[DetachedToolRuntime, Mapping[str, Any], WorkflowLimits, WorkflowResume | None], Awaitable[str]]
    recover: Callable[[DetachedToolRuntime, WorkflowRunStore, Sequence[WorkflowRun]], Awaitable[list[WorkflowRun]]]
    prepare_job: Callable[
        [
            DetachedToolRuntime,
            Mapping[str, Any],
            WorkflowLimits,
            WorkflowResume | None,
            str,
            ToolJobRuntime,
        ],
        JobSpec,
    ]


@dataclass(frozen=True)
class DetachedRequesterContext:
    """Authenticated requester authority for tools without a Matrix conversation."""

    requester_id: str
    config: Config
    runtime_paths: RuntimePaths
    agent_reply_memberships: AgentReplyMembershipIndex
    config_provider: Callable[[], Config | None]
    budget_monitor: BudgetMonitor | None
    turn_restrictions: TurnRestrictions = field(default_factory=TurnRestrictions)
    plugins: ConfigPlugins | None = None
    hooks: HookBindings | None = None
    workflow_host: HeadlessWorkflowHost | None = None
    job_host: DetachedJobTurn | None = None


@dataclass(frozen=True)
class ToolRuntimeContext:
    """Shared runtime metadata available to all tools."""

    agent_name: str
    target: MessageTarget
    requester_id: str
    client: nio.AsyncClient
    config: Config
    runtime_paths: RuntimePaths
    # The plugin generation this turn captured when it started: its tool factories and tool hooks both come from it.
    plugins: ConfigPlugins
    conversation_reader: ConversationReader
    relations: RelationLookup
    agent_reply_memberships: AgentReplyMembershipIndex | None = None
    transport_agent_name: str | None = None
    active_model_name: str | None = None
    room: nio.MatrixRoom | None = None
    storage_path: Path | None = None
    attachment_ids: tuple[str, ...] = field(default_factory=tuple)
    runtime_attachment_ids: list[str] = field(default_factory=list)
    runtime_media_attachments: dict[str, RuntimeEncryptedMediaAttachment] = field(default_factory=dict)
    # The turn's hook registry (its plugins' hooks) and its bot's Matrix capabilities when the turn started.
    hooks: HookBindings = field(default_factory=HookBindings)
    correlation_id: str | None = None
    message_received_depth: int = 0
    orchestrator: OrchestratorRuntime | None = None
    tool_function_filter: Callable[[ToolFunction], bool] | None = None
    # Persona of the authored subagent running this turn; copies it authors stay within its tools, skills, and knowledge.
    persona: SubagentPersona | None = None
    membership: PrincipalStore | None = None
    membership_turn_id: str | None = None
    source_kind: str | None = None
    silent: bool = field(default=False, kw_only=True)
    config_provider: Callable[[], Config] | None = None
    cli_approval_handler: Callable[[PausedAttempt], Awaitable[tuple[RunRequirement, ...]]] | None = None
    # What posted this turn's message when a hook did; a resumed approval turn restores it.
    hook_source: str | None = None
    turn_restrictions: TurnRestrictions = field(default_factory=TurnRestrictions, kw_only=True)
    # Whether a call may name a workspace file for its result (``mindroom_output_path``); a silent listening turn's may
    # not, as the room text driving it would pick the file.
    tool_output_paths: bool = True
    # Whether people see this turn's calls in its reply, which tool hooks read as ``shown``; only a reply that shows tool
    # calls in a turn that is not quiet sets it.
    tool_calls_shown: bool = False
    # Whether an approval resumed this team reply, which then ends on the models it paused with. Its delegated children
    # inherit the flag, but can still continue on another model.
    _resumed_team_reply: bool = field(default=False, kw_only=True, repr=False, compare=False)
    # Quiet turns can send explicitly without a final reply; detached tool calls have no reply at all.
    _matrix_reply_available: bool = field(default=False, kw_only=True, repr=False, compare=False)
    # Reply turn identity, and in a delegated child the turn that delegated it. Voice dispatches need no reply turn ID.
    turn_id: str | None = None
    parent_turn_id: str | None = None
    _delegated_child: bool | None = field(default=None, kw_only=True, repr=False, compare=False)
    # Background gateways keep the normal worker even when their durable owner belongs to a thread.
    _background_worker: bool = field(default=False, kw_only=True, repr=False, compare=False)
    # Vetted fork parent ``(room_id, thread_id)`` scopes loaded into this turn's history.
    fork_parent_scopes: frozenset[tuple[str, str]] = frozenset()
    automation_origin: str | None = None
    # Only reply contexts collect contributions; member and delegated views share the reply's list.
    _memory_exposures: list[MemoryExposure] | None = field(default=None, kw_only=True, repr=False, compare=False)
    # Delegated turns keep the root reply's ID alongside its shared exposure ledger.
    _memory_exposure_turn_id: str | None = field(default=None, kw_only=True, repr=False, compare=False)
    # Threads resolved during this turn; underscore-prefixed so it stays out of the plugin API constructor signature
    # while remaining an init field so ``replace(...)`` views (e.g. ``tool_runtime_model_context``) share the same set.
    _resolved_thread_ids: set[str] = field(default_factory=set, kw_only=True, repr=False, compare=False)

    @property
    def current_config(self) -> Config:
        """Return the managed runtime's current config or this detached snapshot."""
        return self.config_provider() if self.config_provider is not None else self.config

    @property
    def is_delegated_child(self) -> bool:
        """Whether this turn is a delegated child for requester authorization."""
        return self._delegated_child if self._delegated_child is not None else self.parent_turn_id is not None

    @property
    def matrix_reply_available(self) -> bool:
        """Whether tools should leave ordinary text for the turn's normal Matrix reply."""
        return self._matrix_reply_available

    def with_turn_restrictions(self, restrictions: TurnRestrictions) -> ToolRuntimeContext:
        """Add restrictions without relaxing any retained limits."""
        combined = TurnRestrictions.combine((self.turn_restrictions, restrictions))
        return self if combined == self.turn_restrictions else replace(self, turn_restrictions=combined)

    def judgment_observation(
        self,
        *,
        agent_name: str | None = None,
        target: tuple[str, str | None] | None = None,
    ) -> AbstractContextManager[None]:
        """Observe judgments for this tool's agent and room, unless checking a different destination."""
        room_id, thread_id = target if target is not None else (self.room_id, self.resolved_thread_id)
        return judgment_observation(
            self.hooks,
            self.current_config,
            self.runtime_paths,
            owner=self.orchestrator,
            correlation_id=self.correlation_id,
            agent_name=agent_name or self.agent_name,
            room_id=room_id,
            thread_id=thread_id,
            turn_id=self.turn_id,
            parent_turn_id=self.parent_turn_id,
        )

    @property
    def recipient(self) -> str:
        """The entity whose Matrix account answers this turn: its team transport, or the agent itself."""
        return self.transport_agent_name or self.agent_name

    @property
    def budget_monitor(self) -> BudgetMonitor | None:
        """Return the managed runtime's spend monitor; detached contexts have none."""
        return self.orchestrator.budgets if self.orchestrator is not None else None

    @property
    def resolved_thread_ids(self) -> set[str]:
        """Threads resolved during this turn, shared across ``replace(...)`` copies."""
        return self._resolved_thread_ids

    def require_agent_reply_memberships(self) -> AgentReplyMembershipIndex:
        """Return the injected index or reject membership-aware extension work."""
        if self.agent_reply_memberships is None:
            msg = "Tool runtime context requires the managed membership index for membership-aware authorization."
            raise RuntimeError(msg)
        return self.agent_reply_memberships

    async def responder_candidates_for_current_room(
        self,
        room: nio.MatrixRoom,
        requester_user_id: str,
    ) -> list[MatrixID]:
        """Resolve current-room candidates through this context's membership boundary.

        Inside a turn (``membership_turn_id`` set) the candidates come from the
        member cache the turn already resolved, even when that turn's refresh
        failed: a tool call must not see a different room than the routing
        decision that dispatched it. Detached contexts refresh on demand.
        """
        from mindroom.authorization import (  # noqa: PLC0415
            responder_candidate_entities_from_cached_room,
            responder_candidate_entities_with_membership_refresh,
        )

        if room.room_id != self.room_id:
            msg = "Tool runtime current-room candidate resolution requires the context room"
            raise ValueError(msg)
        config = self.current_config
        membership_index = self.require_agent_reply_memberships()
        if self.membership_turn_id is not None:
            return responder_candidate_entities_from_cached_room(
                room,
                requester_user_id,
                config,
                self.runtime_paths,
                membership_index,
            )
        return await responder_candidate_entities_with_membership_refresh(
            self.client,
            room,
            requester_user_id,
            config,
            self.runtime_paths,
            membership_index,
        )

    @property
    def execution_identity(self) -> ToolExecutionIdentity:
        """Who this call runs for: the agent, the account that answers, the requester, and the conversation.

        Derived from the fields on every read, so a ``replace`` that rebinds the agent or target never leaves it stale.
        """
        return _matrix_execution_identity(
            self.target,
            agent_name=self.agent_name,
            transport_agent_name=self.transport_agent_name,
            requester_id=self.requester_id,
            runtime_paths=self.runtime_paths,
        )

    @property
    def room_id(self) -> str:
        """Return the canonical target room ID."""
        return self.target.room_id

    @property
    def thread_id(self) -> str | None:
        """Return the source thread ID from the canonical target."""
        return self.target.source_thread_id

    @property
    def resolved_thread_id(self) -> str | None:
        """Return the effective thread root from the canonical target."""
        return self.target.resolved_thread_id

    @property
    def reply_to_event_id(self) -> str | None:
        """Return the reply event ID from the canonical target."""
        return self.target.reply_to_event_id

    @property
    def session_id(self) -> str:
        """Return the session ID from the canonical target."""
        return self.target.session_id

    def worker_target(self) -> ResolvedWorkerTarget:
        """Resolve the worker target for toolkits built on behalf of this dispatch.

        Tools that compose other registered tools at call time (plugins
        building search backends, sub-toolkits) need the same worker target
        that agent toolkit construction uses, so requester-scoped state —
        OAuth MCP sessions, scoped credentials — resolves identically.

        Raises:
            ValueError: When the context names a configured team or the
                router rather than an agent, which only a configured team's
                leader and router dispatches do. They offer no plugin tools and
                have no single agent execution scope for a composed toolkit to
                mirror; a team member's calls run under the member's own
                context.

        """
        if self.agent_name not in self.config.agents:
            msg = (
                f"resolve_worker_target requires an agent dispatch; {self.agent_name!r} is not a configured agent. "
                "Team and router dispatches have no single agent execution scope."
            )
            raise ValueError(msg)
        return _tool_worker_target(self)

    # Preserve the established ToolRuntimeContext API for plugins.
    resolve_worker_target = worker_target

    def agent_workspace_root(self, *, create: bool = False) -> Path:
        """Return the workspace of the agent this dispatch runs as, at the primary's path for it.

        A private agent's workspace is its requester's. ``create`` makes the workspace, and a private instance's owner
        record, when they do not exist yet.
        """
        return _agent_workspace_root(self, create=create)


@dataclass(frozen=True, slots=True)
class DetachedToolRuntime:
    """Roomless owner of a durable tool call, with no Matrix or delivery authority."""

    authority: DetachedRequesterContext
    execution_identity: ToolExecutionIdentity
    correlation_id: str | None = None
    tool_function_filter: Callable[[ToolFunction], bool] | None = None
    persona: SubagentPersona | None = None

    @property
    def hooks(self) -> HookBindings:
        """Return the same bindings as the detached agent and its CLI catalog."""
        return self.authority.hooks if self.authority.hooks is not None else HookBindings()

    @property
    def config(self) -> Config:
        """Return the validated invocation config."""
        return self.authority.config

    @property
    def plugins(self) -> ConfigPlugins:
        """Return the invocation's admitted plugins."""
        plugins = self.authority.plugins
        assert plugins is not None
        return plugins

    @property
    def current_config(self) -> Config:
        """Return the invocation config, which is not reloaded by a managed runtime."""
        return self.config

    @property
    def runtime_paths(self) -> RuntimePaths:
        """Return the invocation's runtime paths."""
        return self.authority.runtime_paths

    @property
    def agent_name(self) -> str:
        """Return the agent that owns the call."""
        return self.execution_identity.agent_name

    @property
    def requester_id(self) -> str:
        """Return the authenticated requester."""
        return self.authority.requester_id

    @property
    def turn_restrictions(self) -> TurnRestrictions:
        """Return the durable invocation's restrictions."""
        return self.authority.turn_restrictions

    def agent_workspace_root(self, *, create: bool = False) -> Path:
        """Return the actual owner workspace, not the tool workdir override."""
        return _agent_workspace_root(self, create=create)

    def worker_target(self) -> ResolvedWorkerTarget:
        """Resolve the live tool routing target independently of a durable row."""
        return _tool_worker_target(self)


type ToolExecutionContext = ToolRuntimeContext | DetachedToolRuntime


def with_derived_turn_restrictions[ContextT: ToolExecutionContext](
    context: ContextT,
    extra: TurnRestrictions | None,
) -> ContextT:
    """Keep both sets of denials across a turn boundary, without carrying any same-turn exception."""
    restrictions = TurnRestrictions.combine((context.turn_restrictions, extra)).derived()
    if restrictions == context.turn_restrictions:
        return context
    if isinstance(context, DetachedToolRuntime):
        return replace(context, authority=replace(context.authority, turn_restrictions=restrictions))
    return replace(context, turn_restrictions=restrictions)


def tool_execution_scope(context: ToolExecutionContext) -> AbstractContextManager[None]:
    """Bind the correct tool authority, without inventing a Matrix context for a detached owner."""
    if isinstance(context, DetachedToolRuntime):
        return detached_authority_scope(context.authority, context.execution_identity)
    return tool_runtime_context(context)


def _tool_worker_target(context: ToolExecutionContext) -> ResolvedWorkerTarget:
    # why-lazy: runtime resolution loads the config and credential modules, which slim tool authoring must not.
    from mindroom.runtime_resolution import resolve_agent_execution  # noqa: PLC0415

    execution = resolve_agent_execution(
        context.agent_name,
        context.config,
        context.runtime_paths,
        execution_identity=context.execution_identity,
    )
    if isinstance(context, ToolRuntimeContext) and context._background_worker:
        return execution.worker_target
    return execution.tool_worker_target(context.config, context.runtime_paths)


def _agent_workspace_root(context: ToolExecutionContext, *, create: bool) -> Path:
    # why-lazy: runtime resolution loads the config and credential modules, which slim tool authoring must not.
    if create:
        from mindroom.runtime_resolution import resolve_agent_runtime  # noqa: PLC0415

        return resolve_agent_runtime(
            context.agent_name,
            context.config,
            context.runtime_paths,
            execution_identity=context.execution_identity,
            create=True,
        ).workspace.root

    from mindroom.runtime_resolution import resolve_agent_storage  # noqa: PLC0415

    storage = resolve_agent_storage(
        context.agent_name,
        context.config,
        context.runtime_paths,
        execution_identity=context.execution_identity,
    )
    return storage.workspace(context.config, context.runtime_paths).root


@dataclass(frozen=True, slots=True)
class WorkerProgressEvent:
    """One worker warmup progress event routed back into streaming delivery."""

    tool_name: str
    function_name: str
    progress: WorkerReadyProgress


@dataclass
class WorkerProgressPump:
    """Bridge worker warmup progress from sync worker threads back to the stream loop."""

    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue[WorkerProgressEvent]
    shutdown: threading.Event


@dataclass
class ToolRuntimeSupport:
    """Own shared tool-runtime context building and scoped execution helpers."""

    runtime: BotRuntimeView
    runtime_paths: RuntimePaths
    storage_path: Path
    agent_name: str
    matrix_id: MatrixID
    resolver: ConversationResolver
    hook_context: HookContextSupport
    membership: PrincipalStore

    def build_context(
        self,
        target: MessageTarget,
        *,
        user_id: str | None,
        agent_name: str | None = None,
        active_model_name: str | None = None,
        attachment_ids: list[str] | tuple[str, ...] | None = None,
        fork_parent_scopes: Collection[tuple[str, str]] = (),
        correlation_id: str | None = None,
        source_envelope: MessageEnvelope | None = None,
        turn_id: str | None = None,
    ) -> ToolRuntimeContext | None:
        """Build shared runtime context for all tool calls."""
        client = self.runtime.client
        if client is None:
            return None
        config = self.runtime.config
        plugins = config_plugins(config, self.runtime_paths)
        return ToolRuntimeContext(
            agent_name=agent_name or self.agent_name,
            target=target,
            requester_id=user_id or self.matrix_id.full_id,
            client=client,
            config=config,
            runtime_paths=self.runtime_paths,
            plugins=plugins,
            conversation_reader=self.resolver.deps.conversation_reader,
            relations=self.resolver.deps.relations,
            transport_agent_name=self.agent_name,
            active_model_name=active_model_name,
            room=self.resolver.cached_room(target.room_id),
            storage_path=self.storage_path,
            attachment_ids=tuple(attachment_ids or ()),
            fork_parent_scopes=frozenset(fork_parent_scopes),
            hooks=replace(self.hook_context.bindings(), registry=plugins.hooks),
            correlation_id=correlation_id,
            turn_id=turn_id,
            message_received_depth=(source_envelope.message_received_depth if source_envelope is not None else 0),
            orchestrator=self.runtime.orchestrator,
            membership=self.membership,
            membership_turn_id=source_envelope.source_event_id if source_envelope is not None else None,
            source_kind=source_envelope.source_kind if source_envelope is not None else None,
            silent=source_envelope is not None and source_envelope.origin.silent,
            automation_origin=(
                source_envelope.origin.effective_automation_origin if source_envelope is not None else None
            ),
            hook_source=source_envelope.hook_source if source_envelope is not None else None,
            turn_restrictions=source_envelope.origin.restrictions if source_envelope else TurnRestrictions(),
            agent_reply_memberships=self.runtime.agent_reply_memberships,
            config_provider=lambda: self.runtime.config,
        )

    def context_for_identity(
        self,
        identity: ToolExecutionIdentity,
        *,
        correlation_id: str | None = None,
    ) -> ToolRuntimeContext | None:
        """Rebuild context for a background operation without inferring missing durable owner authority."""
        if not identity.room_id or not identity.session_id or not identity.requester_id:
            msg = "Tool execution identity requires a room, session, and requester."
            raise ValueError(msg)
        target = MessageTarget(
            room_id=identity.room_id,
            source_thread_id=identity.thread_id,
            resolved_thread_id=identity.resolved_thread_id,
            reply_to_event_id=None,
            session_id=identity.session_id,
        )
        context = self.build_context(
            target,
            user_id=identity.requester_id,
            agent_name=identity.agent_name,
            correlation_id=correlation_id,
        )
        return replace(context, _background_worker=True) if context is not None else None

    def build_turn_context(
        self,
        target: MessageTarget,
        *,
        user_id: str | None,
        agent_name: str | None = None,
        active_model_name: str | None = None,
        attachment_ids: list[str] | tuple[str, ...] | None = None,
        fork_parent_scopes: Collection[tuple[str, str]] = (),
        correlation_id: str | None = None,
        source_envelope: MessageEnvelope | None = None,
        turn_id: str,
        turn_restrictions: TurnRestrictions | None = None,
    ) -> ToolRuntimeContext:
        """Build this bot's turn context, adding any restrictions to those of the source envelope.

        A bot without a Matrix client is restarting.
        """
        context = self.build_context(
            target,
            user_id=user_id,
            agent_name=agent_name,
            active_model_name=active_model_name,
            attachment_ids=attachment_ids,
            fork_parent_scopes=fork_parent_scopes,
            correlation_id=correlation_id,
            source_envelope=source_envelope,
            turn_id=turn_id,
        )
        if context is None:
            msg = f"Agent runtime '{self.agent_name}' is restarting."
            raise RuntimeError(msg)
        return context if turn_restrictions is None else context.with_turn_restrictions(turn_restrictions)

    def build_execution_identity(
        self,
        *,
        target: MessageTarget,
        user_id: str | None,
        agent_name: str | None = None,
    ) -> ToolExecutionIdentity:
        """Build the identity a context this bot builds for ``target`` and ``user_id`` has, before or without one."""
        return _matrix_execution_identity(
            target,
            agent_name=agent_name or self.agent_name,
            transport_agent_name=self.agent_name,
            requester_id=user_id or self.matrix_id.full_id,
            runtime_paths=self.runtime_paths,
        )

    def stream_in_context(
        self,
        *,
        tool_context: ToolRuntimeContext,
        stream_factory: Callable[[], AsyncIterator[_StreamChunk]],
    ) -> AsyncIterator[_StreamChunk]:
        """Wrap one async iterator without spanning tool-runtime tokens across yields."""
        return context_bound_async_stream(
            context_factory=lambda: tool_runtime_context(tool_context),
            stream_factory=stream_factory,
        )


_WORKER_PROGRESS_PUMP: ContextVar[WorkerProgressPump | None] = ContextVar(
    "worker_progress_pump",
    default=None,
)
_CALL_PROGRESS_SINK: ContextVar[Callable[[str], None] | None] = ContextVar("call_progress_sink", default=None)
_CALL_REFUSAL_HOOK: ContextVar[Callable[[], None] | None] = ContextVar("call_refusal_hook", default=None)
_CALL_CANCEL_NEVER_RAN_HOOK: ContextVar[Callable[[], None] | None] = ContextVar(
    "call_cancel_never_ran_hook",
    default=None,
)


class CallOutputStream:
    """The frames of one streamed CLI call on their way to its one reader, and the way to its command's stdin.

    ``frames`` is short: the worker call's thread waits while it is full, which stops the command once its pipes
    fill, so a slow reader never makes MindRoom hold a command's output.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, *, queued_frames: int = 16) -> None:
        self._loop = loop
        self.frames: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=queued_frames)
        # Whether the call's one reader was claimed, and whether what it has not read was dropped by a cancel.
        self.attached = self.closed = False
        # Set once the command's exit arrived. ``stopped`` says that the runner ended it for a cancel and saw its
        # whole process group gone; a command that ended on its own may have left processes running.
        self.ended = asyncio.Event()
        self.stopped = False
        # Writes one chunk (its number, base64 bytes, and whether stdin ends after it) to the command's stdin and
        # returns whether stdin takes more; set once the call's worker request is on its way.
        self.write_stdin: Callable[[int, str, bool], Awaitable[bool]] | None = None

    def put(self, frame: dict[str, object]) -> None:
        """Queue one frame from the worker call's thread; the frames of a call nobody reads any more are dropped."""
        if frame.get("t") == "exit":
            self.stopped = bool(frame.get("cancelled"))
            self._loop.call_soon_threadsafe(self.ended.set)
            if self.stopped:
                return
        queued = asyncio.run_coroutine_threadsafe(self.frames.put(frame), self._loop)
        with suppress(asyncio.QueueShutDown):
            # An event loop that stopped never answers, so the thread waits only while it runs.
            while not queued.done() and self._loop.is_running():
                with suppress(TimeoutError):
                    queued.result(timeout=1.0)
            if queued.done():
                queued.result()

    def close(self) -> None:
        """Drop the frames nobody reads any more, which also wakes the worker call's thread that waits to add one."""
        self.closed = True
        self.frames.shutdown(immediate=True)


_CALL_OUTPUT_STREAM: ContextVar[CallOutputStream | None] = ContextVar("call_output_stream", default=None)


_LIVE_CONFIG_PROVIDER: ContextVar[Callable[[], Config | None] | None] = ContextVar(
    "live_config_provider",
    default=None,
)


@contextmanager
def live_config_context(provider: Callable[[], Config | None] | None) -> Iterator[None]:
    """Bind live config for a request without establishing requester authority."""
    token = _LIVE_CONFIG_PROVIDER.set(provider)
    try:
        yield
    finally:
        _LIVE_CONFIG_PROVIDER.reset(token)


def live_runtime_config() -> Config | None:
    """Return a live config source's current value, never a detached tool snapshot."""
    if (context := get_tool_runtime_context()) is not None:
        if context.config_provider is not None:
            return context.config_provider()
        return context.orchestrator.config if context.orchestrator is not None else None
    if (detached := get_detached_requester_context()) is not None:
        return detached.config_provider()
    provider = _LIVE_CONFIG_PROVIDER.get()
    return provider() if provider is not None else None


def logging_runtime_config(
    config: Config | None,
    *,
    logging_config_provider: Callable[[], Config | None] | None = None,
) -> Config | None:
    """Resolve the live logging source without making it available to policy or tool authorization."""
    provider = logging_config_provider or current_logging_config_provider() or live_runtime_config
    return provider() or config


def payload_logging_vetoed(
    config: Config | None = None,
    agent_name: str | None = None,
    *,
    bound_scope: AIPolicyScope | None = None,
    known_principal: str | None = None,
    logging_config_provider: Callable[[], Config | None] | None = None,
    provider_warnings: bool = False,
) -> bool:
    """Check live opt-outs for scoped principals, falling back to the named entity, identity, or attribution.

    Attribution can still name the parent of a distinct target, or one member of a team.
    Provider-bound principals also apply when a helper's stream is pulled outside its construction scope.
    A configured principal that disappeared from live config vetoes payloads; synthetic names do not.
    Provider warnings omit payloads for team scopes independently of the request log's settings.
    """
    scope = current_ai_policy_scope()
    team_scoped = bool((scope and scope.team) or (bound_scope and bound_scope.team))
    if provider_warnings and team_scoped:
        return True
    live = logging_runtime_config(config, logging_config_provider=logging_config_provider)
    if live is None:
        return False
    principals = (*(scope.principals if scope else ()), *(bound_scope.principals if bound_scope else ()))
    if not principals:
        identity = current_execution_identity()
        name = agent_name or (identity.agent_name if identity else None)
        if not name:
            attributed = current_llm_request_log_context().get("agent_id")
            name = attributed if isinstance(attributed, str) else None
        team = ((config or live).teams.get(name) or live.teams.get(name)) if name and not team_scoped else None
        if provider_warnings and team is not None:
            return True
        principals = tuple(team.agents) if team is not None else (name,) if name else ()
    return any(
        agent.log_llm_requests is False
        if (agent := live.agents.get(name)) is not None
        else name == known_principal or (config is not None and name in config.agents)
        for name in principals
    )


def require_tool_runtime_context() -> ToolRuntimeContext:
    """Return the live request's context, refusing a call made outside one."""
    context = get_tool_runtime_context()
    if context is None:
        msg = "This tool only works while answering a request, and there is none."
        raise ValueError(msg)
    return context


def current_execution_identity() -> ToolExecutionIdentity | None:
    """Return the identity bound to the current turn or tool call, including in model-loop hooks.

    A runner without a Matrix conversation can bind the identity with ``detached_tool_scope``. Return None if no
    identity is bound.
    """
    context = get_tool_runtime_context()
    return context.execution_identity if context is not None else detached_execution_identity()


def current_plugins(config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
    """Use the running turn's captured generation for tool factories and hooks when it has one."""
    if (context := get_tool_runtime_context()) is not None:
        return context.plugins
    return live_plugins(config, runtime_paths)


def live_plugins(config: Config, runtime_paths: RuntimePaths) -> ConfigPlugins:
    """Use the published plugins for admission, or the invocation's pinned plugins in a detached turn."""
    if (
        get_tool_runtime_context() is None
        and (detached := get_detached_requester_context()) is not None
        and (plugins := detached.plugins) is not None
    ):
        if config is detached.config and runtime_paths == detached.runtime_paths:
            return plugins
        return plugins.for_config(config, runtime_paths)
    return config_plugins(config, runtime_paths)


def get_worker_progress_pump() -> WorkerProgressPump | None:
    """Get the current worker progress pump bound to the stream task."""
    return _WORKER_PROGRESS_PUMP.get()


def get_call_progress_sink() -> Callable[[str], None] | None:
    """Return the active CLI call's progress sink, if any."""
    return _CALL_PROGRESS_SINK.get()


def get_call_output_stream() -> CallOutputStream | None:
    """Return where the active CLI call's command streams its output, if the call asked for that."""
    return _CALL_OUTPUT_STREAM.get()


def note_call_refusal() -> None:
    """Record a typed pre-execution named-worker refusal for the active CLI call."""
    if (hook := _CALL_REFUSAL_HOOK.get()) is not None:
        hook()


def note_call_cancelled_never_ran() -> None:
    """Record that the active CLI call was cancelled before dispatch to the worker."""
    if (hook := _CALL_CANCEL_NEVER_RAN_HOOK.get()) is not None:
        hook()


def scope_hook_context_kwargs(
    context: ToolRuntimeContext,
    *,
    event_name: str,
    correlation_id: str,
    scope: HistoryScope,
    session_id: str,
) -> dict[str, Any]:
    """Return the fields of a session or compaction hook context about ``scope``, emitted from ``context``.

    A team scope's hooks name the team as ``agent_name``; an agent scope's name the agent ``context`` runs.
    """
    return {
        **context.hooks.context_kwargs(
            event_name,
            config=context.config,
            runtime_paths=context.runtime_paths,
            correlation_id=correlation_id,
        ),
        "turn_id": context.turn_id,
        "parent_turn_id": context.parent_turn_id,
        "agent_name": scope.scope_id if scope.kind == "team" else context.agent_name,
        "scope": scope,
        "session_id": session_id,
        "room_id": context.room_id,
        "thread_id": context.resolved_thread_id,
    }


def scope_workspace_root(context: ToolRuntimeContext, scope: HistoryScope) -> Path | None:
    """Return the workspace root for ``scope`` under ``context``, or None for teams or unresolvable scopes."""
    if scope.kind != "agent" or scope.scope_id not in context.config.agents:
        return None
    resolved = (
        replace(context, agent_name=scope.scope_id, transport_agent_name=context.recipient)
        if context.agent_name != scope.scope_id
        else context
    )
    try:
        return resolved.agent_workspace_root(create=True)
    except (ValueError, OSError) as exc:
        logger.warning(
            "Failed to resolve workspace root for scope",
            scope=scope.key,
            agent_name=scope.scope_id,
            error=str(exc),
        )
        return None


def _matrix_execution_identity(
    target: MessageTarget,
    *,
    agent_name: str,
    transport_agent_name: str | None,
    requester_id: str,
    runtime_paths: RuntimePaths,
) -> ToolExecutionIdentity:
    """Build the execution identity of one Matrix conversation, keyed by its resolved thread."""
    return build_tool_execution_identity(
        channel="matrix",
        agent_name=agent_name,
        transport_agent_name=transport_agent_name,
        runtime_paths=runtime_paths,
        requester_id=requester_id,
        room_id=target.room_id,
        thread_id=target.resolved_thread_id,
        resolved_thread_id=target.resolved_thread_id,
        session_id=target.session_id,
    )


def attachment_id_available_in_tool_runtime_context(
    context: ToolRuntimeContext,
    attachment_id: str,
) -> bool:
    """Return whether an attachment ID is currently available in context."""
    normalized_attachment_id = attachment_id.strip()
    if not normalized_attachment_id:
        return False
    return (
        normalized_attachment_id in context.attachment_ids
        or normalized_attachment_id in context.runtime_attachment_ids
        or normalized_attachment_id in context.runtime_media_attachments
    )


def list_tool_runtime_attachment_ids(context: ToolRuntimeContext) -> list[str]:
    """Return all attachment IDs currently available in runtime context order."""
    return unique_attachment_ids((*context.attachment_ids, *context.runtime_attachment_ids))


def retained_runtime_attachment_ids(context: ToolRuntimeContext | None) -> tuple[str, ...]:
    """Snapshot a turn's registered files, excluding in-memory encrypted media handles."""
    if context is None:
        return ()
    return tuple(aid for aid in context.runtime_attachment_ids if aid not in context.runtime_media_attachments)


def append_tool_runtime_attachment_id(attachment_id: str) -> ToolRuntimeContext | None:
    """Append an attachment ID to the current tool context, preserving order."""
    context = get_tool_runtime_context()
    if context is None:
        return None

    normalized_attachment_id = attachment_id.strip()
    if not normalized_attachment_id:
        return context
    if attachment_id_available_in_tool_runtime_context(context, normalized_attachment_id):
        return context

    context.runtime_attachment_ids.append(normalized_attachment_id)
    return context


def register_tool_runtime_media_attachment(
    context: ToolRuntimeContext,
    attachment: RuntimeEncryptedMediaAttachment,
) -> None:
    """Register an encrypted media handle for attachment sends during this turn only."""
    existing = context.runtime_media_attachments.get(attachment.attachment_id)
    if existing is not None:
        if existing == attachment:
            return
        msg = f"Runtime attachment ID collision: {attachment.attachment_id}"
        raise ValueError(msg)
    if attachment_id_available_in_tool_runtime_context(context, attachment.attachment_id):
        msg = f"Runtime attachment ID collision: {attachment.attachment_id}"
        raise ValueError(msg)
    context.runtime_media_attachments[attachment.attachment_id] = attachment
    context.runtime_attachment_ids.append(attachment.attachment_id)


def get_tool_runtime_media_attachment(
    context: ToolRuntimeContext,
    attachment_id: str,
) -> RuntimeEncryptedMediaAttachment | None:
    """Resolve one turn-scoped encrypted media handle without touching disk."""
    return context.runtime_media_attachments.get(attachment_id.strip())


@dataclass(slots=True)
class _CustomEventScope:
    call: ToolCall | None  # An external hook phase may have no invocation frame.
    context: ToolRuntimeContext | None
    hooks: HookBindings
    fields: Callable[[str], dict[str, Any]]
    active: bool = True


_CUSTOM_EVENT_SCOPE: ContextVar[_CustomEventScope | None] = ContextVar("custom_event_scope", default=None)


def _matrix_custom_event_fields(context: ToolRuntimeContext, event_name: str) -> dict[str, Any]:
    return {
        **context.hooks.context_kwargs(
            event_name,
            config=context.config,
            runtime_paths=context.runtime_paths,
            correlation_id=context.correlation_id or f"{event_name}:{uuid4().hex}",
        ),
        "turn_id": context.turn_id,
        "parent_turn_id": context.parent_turn_id,
        "room_id": context.room_id,
        "thread_id": context.resolved_thread_id,
        "sender_id": context.requester_id,
        "message_received_depth": context.message_received_depth,
    }


@contextmanager
def custom_event_scope(
    hooks: HookBindings | None = None,
    fields: Callable[[str], dict[str, Any]] | None = None,
) -> Iterator[None]:
    """Permit emission during this call or external hook phase; detached callers supply their hook bindings and fields."""
    context = get_tool_runtime_context()
    if context is not None:
        hooks, fields = context.hooks, partial(_matrix_custom_event_fields, context)
    assert hooks is not None
    assert fields is not None
    scope = _CustomEventScope(current_tool_call(), context, hooks, fields)
    token = _CUSTOM_EVENT_SCOPE.set(scope)
    try:
        yield
    finally:
        scope.active = False  # Tasks that copied the context still share the scope object.
        _CUSTOM_EVENT_SCOPE.reset(token)


async def emit_custom_event(
    plugin_name: str,
    event_name: str,
    payload: dict[str, object],
) -> None:
    """Emit a namespaced custom hook event from tool code on the primary process."""
    event_name = validate_event_name(event_name, allow_builtin=False)
    scope = _CUSTOM_EVENT_SCOPE.get()
    if (
        scope is None
        or not scope.active
        or scope.call is not current_tool_call()
        or scope.context is not get_tool_runtime_context()
    ):
        msg = "emit_custom_event() requires an active tool call or external tool-hook phase"
        raise RuntimeError(msg)
    if scope.hooks.registry.has_hooks(event_name):
        hook_context = CustomEventContext(**scope.fields(event_name), payload=payload, source_plugin=plugin_name)
        await emit(scope.hooks.registry, event_name, hook_context)


def detached_judgment_observation(config: Config, runtime_paths: RuntimePaths) -> AbstractContextManager[None]:
    """Observe a detached judgment through configured plugins, without Matrix bindings or a turn."""
    hooks = config_plugins(config, runtime_paths).hooks
    return judgment_observation(HookBindings(registry=hooks), config, runtime_paths)


@contextmanager
def tool_runtime_context(context: ToolRuntimeContext | None) -> Iterator[None]:
    """Install the tool context; only a full runtime context supplies judgment hooks."""
    # Check the actual type: a minimal context or a Mock with this spec carries no hook bindings.
    observation = (
        context.judgment_observation()
        if context is not None and issubclass(type(context), ToolRuntimeContext)
        else bind_judgment_observer(None)
    )
    with _bind_tool_runtime_context(context), observation:
        yield


@contextmanager
def detached_tool_scope(identity: ToolExecutionIdentity | None) -> Iterator[None]:
    """Run as ``identity`` without inheriting a Matrix context or a custom-event emission scope."""
    with _detached_tool_scope(identity, get_detached_requester_context()):
        yield


@contextmanager
def _detached_tool_scope(
    identity: ToolExecutionIdentity | None,
    authority: DetachedRequesterContext | None,
) -> Iterator[None]:
    if authority is not None and authority.job_host is not None and identity != authority.job_host.session.lead:
        authority = replace(authority, job_host=None)
    with detached_requester_context(authority), tool_runtime_context(None), bind_detached_execution_identity(identity):
        # Batch hooks can run here before a new tool call replaces the enclosing call frame.
        token = _CUSTOM_EVENT_SCOPE.set(None)
        try:
            yield
        finally:
            _CUSTOM_EVENT_SCOPE.reset(token)


@contextmanager
def detached_authority_scope(
    context: DetachedRequesterContext,
    execution_identity: ToolExecutionIdentity,
) -> Iterator[None]:
    """Rebind a detached requester's authority for its prepared tools without inheriting an enclosing room."""
    with _detached_tool_scope(execution_identity, context):
        yield


@contextmanager
def member_tool_scope(member: str, model_name: str) -> Iterator[None]:
    """Run a team member's call as the member, on ``model_name``, still answering through the turn's account.

    The turn's context names the configured team, or for an ad hoc team the agent whose account posts the reply, so
    the member's context keeps that account as the recipient and the turn's hook bindings. A turn without a Matrix
    conversation rebinds its detached identity the same way.
    """
    context = get_tool_runtime_context()
    if context is not None:
        member_context = replace(
            context,
            agent_name=member,
            transport_agent_name=context.recipient,
            active_model_name=model_name,
        )
        with tool_runtime_context(member_context):
            yield
        return
    identity = detached_execution_identity()
    if identity is None:
        yield
        return
    with bind_detached_execution_identity(
        replace(identity, agent_name=member, transport_agent_name=identity.recipient),
    ):
        yield


@contextmanager
def tool_runtime_model_context(model_name: str | None) -> Iterator[None]:
    """Bind ``model_name`` as the ambient context's ``active_model_name`` for one tool call; None binds nothing.

    Tools and plugins read the model a call runs for there.
    """
    context = get_tool_runtime_context()
    if model_name is None or context is None:
        yield
        return
    with tool_runtime_context(replace(context, active_model_name=model_name)):
        yield


@contextmanager
def worker_progress_pump_scope(
    loop: asyncio.AbstractEventLoop,
    queue: asyncio.Queue[WorkerProgressEvent],
) -> Iterator[WorkerProgressPump]:
    """Bind one worker progress pump for the lifetime of one streaming response."""
    pump = WorkerProgressPump(loop=loop, queue=queue, shutdown=threading.Event())
    token = _WORKER_PROGRESS_PUMP.set(pump)
    try:
        yield pump
    finally:
        pump.shutdown.set()
        _WORKER_PROGRESS_PUMP.reset(token)


@contextmanager
def call_progress_sink_scope(
    sink: Callable[[str], None] | None,
    *,
    on_refused: Callable[[], None] | None = None,
    on_cancelled_never_ran: Callable[[], None] | None = None,
    stream: CallOutputStream | None = None,
) -> Iterator[None]:
    """Bind per-call progress, refusal, and cancel hooks, and its output stream, for the lifetime of one CLI tool call."""
    progress_token = _CALL_PROGRESS_SINK.set(sink)
    refusal_token = _CALL_REFUSAL_HOOK.set(on_refused)
    cancel_token = _CALL_CANCEL_NEVER_RAN_HOOK.set(on_cancelled_never_ran)
    stream_token = _CALL_OUTPUT_STREAM.set(stream)
    try:
        yield
    finally:
        _CALL_OUTPUT_STREAM.reset(stream_token)
        _CALL_CANCEL_NEVER_RAN_HOOK.reset(cancel_token)
        _CALL_REFUSAL_HOOK.reset(refusal_token)
        _CALL_PROGRESS_SINK.reset(progress_token)
