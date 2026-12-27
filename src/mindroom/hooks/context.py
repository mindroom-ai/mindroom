"""Hook context and transport dataclasses."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime  # noqa: TC003 - public approval payload annotations are resolved at runtime
from pathlib import PurePath
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mindroom.constants import HOOK_MESSAGE_RECEIVED_DEPTH_KEY, ORIGINAL_SENDER_KEY, ROUTER_AGENT_NAME
from mindroom.interactive_models import InteractivePrompt  # noqa: TC001 - resolve public hook annotations at runtime
from mindroom.logging_config import get_logger
from mindroom.matrix.identity import try_parse_historical_matrix_user_id
from mindroom.requester_identity import (
    is_access_checked_requester_id,
    is_historical_managed_entity_id,
    is_managed_entity_id,
    mindroom_user_id,
)
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.runtime_protocols import SupportsClientConfigOrchestrator  # noqa: TC001
from mindroom.tool_system.events import tool_args_chat_preview
from mindroom.tool_system.plugin_identity import plugin_state_root
from mindroom.tool_system.tool_environment import ToolEnvironment
from mindroom.turn_restrictions import restamp_derived_turn_restrictions

from .registry import HookRegistry
from .sender import send_hook_message
from .state import (
    build_hook_room_state_events_querier,
    build_hook_room_state_putter,
    build_hook_room_state_querier,
    build_hook_room_state_snapshot_querier,
    chain_hook_room_state_events_queriers,
    chain_hook_room_state_putters,
    chain_hook_room_state_queriers,
    chain_hook_room_state_snapshot_queriers,
)
from .types import (
    EVENT_CONTACT_BEFORE_SEND,
    EVENT_DELEGATION_BEFORE_DISPATCH,
    EVENT_TOOL_AFTER_CALL,
    EVENT_TOOL_BEFORE_BATCH,
    EVENT_TOOL_BEFORE_CALL,
    EVENT_TOOL_ENVIRONMENT,
    EVENT_TOOL_RESULT_TRANSFORM,
    EVENT_TURN_AFTER_ANSWER,
    EVENT_TURN_BEFORE_REQUEST,
    ApprovalOutcome,
    EnrichmentCachePolicy,
    EnrichmentItem,
    RoomStateEvent,
    TurnOutcome,
    TurnRerunResult,
    format_hook_source,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from pathlib import Path
    from typing import Protocol

    import nio
    import structlog

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.types import HistoryScope
    from mindroom.hooks.types import HookMessageSender
    from mindroom.judgment.observation import JudgmentSummary
    from mindroom.llm.prompt_cache import PromptCacheStatus
    from mindroom.matrix.agent_message_snapshot import AgentMessageSnapshot
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.provenance import OutboundProvenance
    from mindroom.memory.contracts import MemoryExposure
    from mindroom.message_target import MessageTarget
    from mindroom.run_telemetry import RunTelemetry
    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.scheduling.tasks import ScheduledWorkflow
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.turn_origin import TurnOrigin

    from .registry import HookRegistrySource
    from .types import (
        BoundTurnRerunner,
        HookMatrixAdmin,
        HookRoomStateEventsQuerier,
        HookRoomStatePutter,
        HookRoomStateQuerier,
        HookRoomStateSnapshotQuerier,
        ModelSelectionSource,
        TurnAgentMode,
    )

    class HookAgentMessageSnapshotReader(Protocol):
        """Callable contract for hook-facing agent-message snapshot reads."""

        def __call__(
            self,
            room_id: str,
            thread_id: str | None,
            sender: str,
        ) -> Awaitable[AgentMessageSnapshot | None]:
            """Read the latest visible sender message for one room or thread scope."""


__all__ = [
    "AfterAnswerContext",
    "AfterResponseContext",
    "AgentLifecycleContext",
    "ApprovalDecidedContext",
    "ApprovalDecisionInfo",
    "ApprovalRequestInfo",
    "ApprovalRequestedContext",
    "BeforeRequestContext",
    "BeforeResponseContext",
    "CallHookContext",
    "CancelledResponseContext",
    "CancelledResponseInfo",
    "CompactionHookContext",
    "ConfigReloadedContext",
    "ContactBeforeSendContext",
    "CustomEventContext",
    "DelegationBeforeDispatchContext",
    "DelegationDispatch",
    "FinalResponseDraft",
    "FinalResponseTransformContext",
    "HookBindings",
    "HookContext",
    "HookContextSupport",
    "JudgmentCompletedContext",
    "MessageEnrichContext",
    "MessageEnvelope",
    "MessageReceivedContext",
    "ReactionReceivedContext",
    "RequestMessage",
    "RequestToolCall",
    "ResponseDraft",
    "ResponseResult",
    "RoomMemberJoinedContext",
    "RoomMemberLeftContext",
    "ScheduleFiredContext",
    "SessionHookContext",
    "SystemEnrichContext",
    "ToolAfterCallContext",
    "ToolBatchCall",
    "ToolBeforeBatchContext",
    "ToolBeforeCallContext",
    "ToolEnvironmentContext",
    "ToolResultTransformContext",
    "TranscriptLine",
    "TurnLifecycleContext",
    "TurnPlanContext",
    "TurnPromptCacheEstimate",
    "message_envelope_for_hook_context",
    "service_hook_bindings",
]


class _UnsetType:
    """Sentinel type for omitted optional hook arguments."""


_UNSET = _UnsetType()


@dataclass(frozen=True, slots=True)
class HookBindings:
    """The hook registry and the Matrix capabilities that hooks emitted for one bot or turn receive.

    A turn captures its bot's bindings when it starts; ``registry`` is the registry snapshot it emits to, and
    ``registry_state`` the live state a hook compares that snapshot with (``HookContext.is_active``).
    """

    registry: HookRegistry = field(default_factory=HookRegistry.empty)
    registry_state: HookRegistrySource | None = None
    message_sender: HookMessageSender | None = None
    matrix_admin: HookMatrixAdmin | None = None
    room_state_querier: HookRoomStateQuerier | None = None
    room_state_putter: HookRoomStatePutter | None = None
    agent_message_snapshot_reader: HookAgentMessageSnapshotReader | None = None
    runtime_started_at: float | None = None
    room_state_events_querier: HookRoomStateEventsQuerier | None = field(default=None, kw_only=True)
    room_state_snapshot_querier: HookRoomStateSnapshotQuerier | None = field(default=None, kw_only=True)

    def context_kwargs(
        self,
        event_name: str,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        correlation_id: str,
    ) -> dict[str, Any]:
        """Return the base fields of a ``HookContext`` for ``event_name`` that these bindings emit."""
        return {
            "event_name": event_name,
            "config": config,
            "runtime_paths": runtime_paths,
            "correlation_id": correlation_id,
            "runtime_started_at": self.runtime_started_at,
            "message_sender": self.message_sender,
            "agent_message_snapshot_reader": self.agent_message_snapshot_reader,
            "matrix_admin": self.matrix_admin,
            "room_state_querier": self.room_state_querier,
            "room_state_events_querier": self.room_state_events_querier,
            "room_state_snapshot_querier": self.room_state_snapshot_querier,
            "room_state_putter": self.room_state_putter,
            "_hook_registry_state": self.registry_state,
        }


@dataclass
class HookContextSupport:
    """Own a bot's hook capabilities: its own live client first, and each room's poster or steward for what that cannot do."""

    runtime: SupportsClientConfigOrchestrator
    runtime_paths: RuntimePaths
    agent_name: str
    hook_registry_state: HookRegistrySource
    conversation_reader: ConversationReader
    logger: structlog.stdlib.BoundLogger

    @property
    def registry(self) -> HookRegistry:
        """Return the currently active hook registry snapshot."""
        return self.hook_registry_state.registry

    async def send_message(
        self,
        room_id: str,
        body: str,
        thread_id: str | None,
        source_hook: str,
        extra_content: dict[str, Any] | None,
        *,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
        provenance: OutboundProvenance | None = None,
    ) -> str | None:
        """Send a hook-originated Matrix message as this bot, with the client and config it has when sending."""
        client = self.runtime.client
        if client is None:
            self.logger.warning("Hook send requested before Matrix client is ready", room_id=room_id)
            return None
        event_id = await send_hook_message(
            client,
            self.runtime.config,
            self.runtime_paths,
            room_id,
            body,
            thread_id,
            source_hook,
            extra_content,
            trigger_dispatch=trigger_dispatch,
            mentions=mentions,
            wake_mentioned=wake_mentioned,
            conversation_reader=self.conversation_reader,
            provenance=provenance,
        )
        if event_id:
            self.logger.info("Sent hook message", event_id=event_id, room_id=room_id, source_hook=source_hook)
            return event_id
        self.logger.error("Failed to send hook message", room_id=room_id, source_hook=source_hook)
        return None

    async def _agent_message_snapshot(
        self,
        room_id: str,
        thread_id: str | None,
        sender: str,
    ) -> AgentMessageSnapshot | None:
        """Read the latest visible message ``sender`` has in one of this bot's conversations."""
        # Imported on first use: the conversation reads pull nio, which the slim plugin-API import path must not.
        from mindroom.matrix.conversation_reads import latest_agent_message_snapshot  # noqa: PLC0415

        return await latest_agent_message_snapshot(
            self.conversation_reader,
            room_id=room_id,
            thread_id=thread_id,
            sender=sender,
        )

    def _message_sender(self) -> HookMessageSender | None:
        """Return the sender bound into hook contexts: this bot's own while it has a client, else each room's poster."""
        if self.runtime.client is not None:
            return self.send_message
        return _room_poster_sender(self.runtime.orchestrator)

    def _room_state_querier(self) -> HookRoomStateQuerier:
        """Return the room-state querier: own client; steward for unjoined rooms or non-``M_NOT_FOUND`` errors."""
        client = self.runtime.client
        steward = _steward_state_querier(self.runtime.orchestrator)
        if client is None:
            return steward
        return chain_hook_room_state_queriers(client, steward)

    def _room_state_events_querier(self) -> HookRoomStateEventsQuerier:
        """Read state events as this bot first, then as the room's steward if needed."""
        client = self.runtime.client
        steward = _steward_state_events_querier(self.runtime.orchestrator)
        return steward if client is None else chain_hook_room_state_events_queriers(client, steward)

    def _room_state_snapshot_querier(self) -> HookRoomStateSnapshotQuerier:
        """Read a state snapshot as this bot first, then as the room's steward if needed."""
        client = self.runtime.client
        steward = _steward_state_snapshot_querier(self.runtime.orchestrator)
        return steward if client is None else chain_hook_room_state_snapshot_queriers(client, steward)

    def _room_state_putter(self) -> HookRoomStatePutter:
        """Return the room-state putter bound into hook contexts: this bot's own client, else the room's steward."""
        client = self.runtime.client
        return chain_hook_room_state_putters(
            None if client is None else build_hook_room_state_putter(client),
            _steward_state_putter(self.runtime.orchestrator),
        )

    def matrix_admin(self) -> HookMatrixAdmin | None:
        """Return the Matrix admin helper bound into hook contexts, which only the owner account's client backs."""
        if self.agent_name != ROUTER_AGENT_NAME:
            return _owner_matrix_admin(self.runtime.orchestrator)
        if self.runtime.client is None:
            return None
        # Imported on first use so the tool-registry import chain stays free
        # of the nio matrix-client import (#1436).
        from .matrix_admin import build_hook_matrix_admin  # noqa: PLC0415

        return build_hook_matrix_admin(self.runtime.client, self.runtime_paths, config=self.runtime.config)

    def bindings(self) -> HookBindings:
        """Return the bot's hook bindings as they are now."""
        return HookBindings(
            registry=self.registry,
            registry_state=self.hook_registry_state,
            message_sender=self._message_sender(),
            matrix_admin=self.matrix_admin(),
            room_state_querier=self._room_state_querier(),
            room_state_events_querier=self._room_state_events_querier(),
            room_state_snapshot_querier=self._room_state_snapshot_querier(),
            room_state_putter=self._room_state_putter(),
            agent_message_snapshot_reader=self._agent_message_snapshot,
            runtime_started_at=self.runtime.runtime_started_at,
        )

    def base_kwargs(self, event_name: str, correlation_id: str) -> dict[str, Any]:
        """Return the base fields of a hook context the bot emits now."""
        return self.bindings().context_kwargs(
            event_name,
            config=self.runtime.config,
            runtime_paths=self.runtime_paths,
            correlation_id=correlation_id,
        )


def _as_room_bot[T](
    pick: Callable[[str], AgentBot | None],
    capability: Callable[[AgentBot, nio.AsyncClient], Callable[..., Awaitable[T]]],
    refused: T,
) -> Callable[..., Awaitable[T]]:
    """Return one capability of the bot ``pick`` names for each call's room, which a reload waits for.

    A room with no such bot, or with one that is stopping or closed its client, gives ``refused``.
    """

    async def call(room_id: str, *args: Any, **options: Any) -> T:  # noqa: ANN401
        # Imported on first use: the slim plugin-API import path must not pull nio.
        import nio  # noqa: PLC0415

        bot = pick(room_id)
        if bot is None:
            return refused
        try:
            # Replacement-only: draining work can still send or touch room state through its room's bot at shutdown.
            async with bot.admission_fence():
                return refused if bot.client is None else await capability(bot, bot.client)(room_id, *args, **options)
        except (ResponseAdmissionRefusedError, nio.LocalProtocolError):
            return refused

    return call


def _room_poster_sender(orchestrator: OrchestratorRuntime) -> HookMessageSender:
    """Return a sender that sends each message as the poster of its room."""
    return _as_room_bot(orchestrator.room_poster, lambda poster, _client: poster.hook_context.send_message, None)


def _steward_state_querier(orchestrator: OrchestratorRuntime) -> HookRoomStateQuerier:
    return _as_room_bot(orchestrator.room_steward, lambda _bot, client: build_hook_room_state_querier(client), None)


def _steward_state_events_querier(orchestrator: OrchestratorRuntime) -> HookRoomStateEventsQuerier:
    return _as_room_bot(
        orchestrator.room_steward,
        lambda _bot, client: build_hook_room_state_events_querier(client),
        None,
    )


def _steward_state_snapshot_querier(orchestrator: OrchestratorRuntime) -> HookRoomStateSnapshotQuerier:
    return _as_room_bot(
        orchestrator.room_steward,
        lambda _bot, client: build_hook_room_state_snapshot_querier(client),
        None,
    )


def _steward_state_putter(orchestrator: OrchestratorRuntime) -> HookRoomStatePutter:
    return _as_room_bot(orchestrator.room_steward, lambda _bot, client: build_hook_room_state_putter(client), False)


def _owner_matrix_admin(orchestrator: OrchestratorRuntime) -> HookMatrixAdmin | None:
    """Return the owner account's Matrix admin helper while that account runs, None in a runtime without one."""
    owner = orchestrator.agent_bots.get(ROUTER_AGENT_NAME)
    return None if owner is None else owner.hook_context.matrix_admin()


def service_hook_bindings(orchestrator: OrchestratorRuntime, registry_state: HookRegistrySource) -> HookBindings:
    """Return the bindings of a runtime's own hooks: each room's poster sends, and its steward reads and writes state."""
    started = (bot.hook_context.runtime.runtime_started_at for bot in orchestrator.agent_bots.values())
    return HookBindings(
        registry=registry_state.registry,
        registry_state=registry_state,
        message_sender=_room_poster_sender(orchestrator),
        matrix_admin=_owner_matrix_admin(orchestrator),
        room_state_querier=_steward_state_querier(orchestrator),
        room_state_events_querier=_steward_state_events_querier(orchestrator),
        room_state_snapshot_querier=_steward_state_snapshot_querier(orchestrator),
        room_state_putter=_steward_state_putter(orchestrator),
        runtime_started_at=min(started, default=time.time()),
    )


@dataclass(frozen=True, slots=True)
class MessageEnvelope:
    """Normalized inbound message shape used by message hooks."""

    source_event_id: str
    target: MessageTarget
    body: str
    attachment_ids: tuple[str, ...]
    mentioned_agents: tuple[str, ...]
    agent_name: str
    origin: TurnOrigin = field(kw_only=True)
    hook_source: str | None = None
    message_received_depth: int = 0
    dispatch_policy_source_kind: str | None = None

    def __post_init__(self) -> None:
        """Validate runtime invariants not enforced by dataclass typing."""
        if self.origin is None:
            message = "MessageEnvelope.origin is required"
            raise TypeError(message)

    @property
    def room_id(self) -> str:
        """Return the canonical target room ID."""
        return self.target.room_id

    @property
    def requester_id(self) -> str:
        """Return the canonical requester ID."""
        return self.origin.requester_id

    @property
    def sender_id(self) -> str:
        """Return the canonical transport sender ID."""
        return self.origin.transport_sender_id

    @property
    def source_kind(self) -> str:
        """Return the canonical ingress source kind."""
        return self.origin.source_kind


@dataclass(slots=True)
class ResponseDraft:
    """Mutable outbound response candidate for before-response hooks."""

    response_text: str
    response_kind: str
    tool_trace: list[ToolTraceEntry] | None
    extra_content: dict[str, Any] | None
    envelope: MessageEnvelope
    suppress: bool = False


@dataclass(slots=True)
class FinalResponseDraft:
    """Mutable text-only outbound response candidate for final-response hooks."""

    response_text: str
    response_kind: str
    envelope: MessageEnvelope


@dataclass(frozen=True, slots=True)
class ResponseResult:
    """Final outcome after send or edit."""

    response_text: str
    response_event_id: str
    delivery_kind: str
    response_kind: str
    envelope: MessageEnvelope
    interactive_prompt: InteractivePrompt | None = field(default=None, kw_only=True)
    revision_event_id: str | None = field(default=None, kw_only=True)


@dataclass(slots=True)
class HookContext:
    """Base fields available to every hook."""

    _hook_registry_state: HookRegistrySource | None = field(default=None, kw_only=True, repr=False, compare=False)
    _hook_registry_snapshot: HookRegistry | None = field(default=None, kw_only=True, repr=False, compare=False)
    event_name: str
    config: Config
    runtime_paths: RuntimePaths
    correlation_id: str
    # `emit` fills these three with each hook's own before calling it.
    plugin_name: str = field(default="", kw_only=True)
    settings: dict[str, Any] = field(default_factory=dict, kw_only=True)
    logger: structlog.stdlib.BoundLogger = field(default_factory=lambda: get_logger("mindroom.hooks"), kw_only=True)
    runtime_started_at: float | None = field(default=None, kw_only=True)
    message_sender: HookMessageSender | None = field(default=None, kw_only=True)
    agent_message_snapshot_reader: HookAgentMessageSnapshotReader | None = field(
        default=None,
        kw_only=True,
    )
    matrix_admin: HookMatrixAdmin | None = field(default=None, kw_only=True)
    room_state_querier: HookRoomStateQuerier | None = field(default=None, kw_only=True)
    room_state_putter: HookRoomStatePutter | None = field(default=None, kw_only=True)
    # The agent turn this hook runs in, and in a delegated child's turn the turn that delegated it; None outside a turn.
    turn_id: str | None = field(default=None, kw_only=True)
    parent_turn_id: str | None = field(default=None, kw_only=True)
    room_state_events_querier: HookRoomStateEventsQuerier | None = field(default=None, kw_only=True)
    room_state_snapshot_querier: HookRoomStateSnapshotQuerier | None = field(default=None, kw_only=True)

    def is_active(self) -> bool:
        """Return whether this hook still belongs to the live registry snapshot."""
        return (
            self._hook_registry_state is not None
            and self._hook_registry_snapshot is not None
            and self._hook_registry_state.registry is self._hook_registry_snapshot
        )

    @property
    def state_root(self) -> Path:
        """Return the plugin's own state directory, created at mode 0700 on first access."""
        return plugin_state_root(self.runtime_paths.storage_root, self.plugin_name)

    async def send_message(
        self,
        room_id: str,
        text: str,
        *,
        thread_id: str | None = None,
        extra_content: dict[str, Any] | None = None,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
        requester_id: str | None = None,
    ) -> str | None:
        """Send a Matrix message from a hook and return the event ID when available.

        Plain ``hook`` sends may still dispatch when they satisfy the
        usual routing rules. When *trigger_dispatch* is True the message
        uses source_kind ``hook_dispatch``, which also bypasses the
        normal "ignore other agent unless mentioned" ingress gate before
        re-entering the normal dispatch pipeline. Automation that
        originates from ``message:received`` re-enters
        ``message:received`` at most once: MindRoom skips the origin
        plugin on the first synthetic hop, then suppresses deeper
        ``message:received`` re-entry for the rest of that synthetic
        chain to avoid cross-plugin feedback loops.
        *mentions* lists every Matrix user ID the message mentions, so
        names quoted in *text* mention nobody else, and *wake_mentioned*
        False keeps every agent it mentions from being activated by that
        mention.
        """
        effective_requester_id = _requester_id_for_hook_send(self, requester_id)
        if self.message_sender is None:
            self.logger.warning("send_message called but no sender registered")
            return None
        resolved_extra_content = dict(extra_content or {})
        envelope = message_envelope_for_hook_context(self)
        if envelope is not None and envelope.origin.restrictions.is_restricted:
            restamp_derived_turn_restrictions(resolved_extra_content, envelope.origin.restrictions)
        if effective_requester_id is None and trigger_dispatch:
            effective_requester_id = mindroom_user_id(self.config, self.runtime_paths)
        # A Matrix edit's replacement content becomes the visible message after applying the edit.
        layers = [resolved_extra_content]
        if isinstance(replacement := resolved_extra_content.get("m.new_content"), Mapping):
            resolved_extra_content["m.new_content"] = inner = dict(replacement)
            layers.append(inner)
        for layer in layers:
            layer.pop(ORIGINAL_SENDER_KEY, None)
            if effective_requester_id:
                layer[ORIGINAL_SENDER_KEY] = effective_requester_id
        resolved_extra_content[HOOK_MESSAGE_RECEIVED_DEPTH_KEY] = _message_received_depth_for_hook_send(self)
        return await self.message_sender(
            room_id,
            text,
            thread_id,
            format_hook_source(self.plugin_name, self.event_name),
            resolved_extra_content,
            trigger_dispatch=trigger_dispatch,
            mentions=mentions,
            wake_mentioned=wake_mentioned,
        )

    async def query_room_state(
        self,
        room_id: str,
        event_type: str,
        state_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Query Matrix room state and return the result when a querier is available."""
        if self.room_state_querier is None:
            self.logger.warning("No room state querier available")
            return None
        return await self.room_state_querier(room_id, event_type, state_key)

    async def query_room_state_events(self, room_id: str, event_type: str) -> dict[str, RoomStateEvent] | None:
        """Read the current state events of this type by state key, including their Matrix senders."""
        if self.room_state_events_querier is None:
            self.logger.warning("No room state events querier available")
            return None
        return await self.room_state_events_querier(room_id, event_type)

    async def query_room_state_snapshot(
        self,
        room_id: str,
        event_types: Sequence[str],
    ) -> dict[str, dict[str, RoomStateEvent]] | None:
        """Read current events grouped by type and state key from one complete room-state response."""
        if self.room_state_snapshot_querier is None:
            return None
        return await self.room_state_snapshot_querier(room_id, tuple(event_types))

    async def get_latest_agent_message_snapshot(
        self,
        room_id: str,
        sender: str,
        *,
        thread_id: str | None = None,
    ) -> AgentMessageSnapshot | None:
        """Return the latest visible sender message when a reader is available."""
        if self.agent_message_snapshot_reader is None:
            self.logger.warning("No agent-message snapshot reader available")
            return None
        return await self.agent_message_snapshot_reader(
            room_id=room_id,
            thread_id=thread_id,
            sender=sender,
        )

    async def put_room_state(
        self,
        room_id: str,
        event_type: str,
        state_key: str,
        content: dict[str, Any],
    ) -> bool:
        """Write a Matrix room state event and return ``True`` on success."""
        if self.room_state_putter is None:
            self.logger.warning("No room state putter available")
            return False
        return await self.room_state_putter(room_id, event_type, state_key, content)


@dataclass(slots=True)
class MessageReceivedContext(HookContext):
    """Context for message:received hooks."""

    envelope: MessageEnvelope
    skip_plugin_names: frozenset[str] = field(default_factory=frozenset)
    suppress: bool = False
    # Whether the envelope is a steward's hidden route of a person's message, which ran the room's hooks as it arrived.
    _routed: bool = field(default=False, kw_only=True, repr=False, compare=False)


@dataclass(slots=True)
class MessageEnrichContext(HookContext):
    """Context for message:enrich hooks."""

    envelope: MessageEnvelope
    target_entity_name: str
    target_member_names: tuple[str, ...] | None
    _items: list[EnrichmentItem] = field(default_factory=list)

    def add_metadata(
        self,
        key: str,
        text: str,
        *,
        cache_policy: EnrichmentCachePolicy = "volatile",
        persist: bool = True,
    ) -> None:
        """Append one enrichment item for this hook."""
        self._items.append(EnrichmentItem(key=key, text=text, cache_policy=cache_policy, persist=persist))


@dataclass(slots=True)
class SystemEnrichContext(HookContext):
    """Context for system:enrich hooks."""

    envelope: MessageEnvelope
    target_entity_name: str
    target_member_names: tuple[str, ...] | None
    _items: list[EnrichmentItem] = field(default_factory=list)

    def add_instruction(
        self,
        key: str,
        text: str,
        *,
        cache_policy: EnrichmentCachePolicy = "volatile",
    ) -> None:
        """Append one instruction to this turn."""
        self._items.append(EnrichmentItem(key=key, text=text, cache_policy=cache_policy))


@dataclass(slots=True)
class BeforeResponseContext(HookContext):
    """Context for message:before_response hooks."""

    draft: ResponseDraft
    memory_exposures: tuple[MemoryExposure, ...] = field(default=(), kw_only=True)


@dataclass(slots=True)
class FinalResponseTransformContext(HookContext):
    """Context for message:final_response_transform hooks."""

    draft: FinalResponseDraft
    memory_exposures: tuple[MemoryExposure, ...] = field(default=(), kw_only=True)


@dataclass(slots=True)
class AfterResponseContext(HookContext):
    """Context for message:after_response hooks."""

    result: ResponseResult
    run: RunTelemetry | None = field(default=None, kw_only=True)
    memory_exposures: tuple[MemoryExposure, ...] = field(default=(), kw_only=True)


@dataclass(frozen=True, slots=True)
class CancelledResponseInfo:
    """Facts available when final delivery ends on the cancelled/failure cleanup path."""

    envelope: MessageEnvelope
    visible_response_event_id: str | None = None
    response_kind: str = "ai"
    failure_reason: str | None = None


@dataclass(slots=True)
class CancelledResponseContext(HookContext):
    """Context for message:cancelled hooks."""

    info: CancelledResponseInfo
    run: RunTelemetry | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class TurnPromptCacheEstimate:
    """An idle-time estimate for the default model, not evidence of a provider cache hit."""

    status: PromptCacheStatus
    reason: str
    idle_seconds: float | None = None


@dataclass(slots=True)
class TurnPlanContext(HookContext):
    """The inputs and default choices of one agent turn before it runs."""

    envelope: MessageEnvelope
    agent_name: str
    session_id: str
    prompt: str
    has_media: bool
    default_model_name: str
    model_source: ModelSelectionSource
    model_locked: bool
    default_agent_mode: TurnAgentMode
    mode_locked: bool
    available_models: tuple[str, ...]
    available_tools: tuple[str, ...]
    minimal_mode_available: bool
    prompt_cache_idle_estimate: TurnPromptCacheEstimate
    is_regeneration: bool = False
    is_rerun: bool = False
    rerun_of_event_id: str | None = None
    available_workflows: tuple[str, ...] = ()


@dataclass(slots=True)
class TurnLifecycleContext(HookContext):
    """Context for turn:started, turn:paused, turn:resumed, and turn:ended hooks."""

    envelope: MessageEnvelope
    # How the turn ended; set only for turn:ended.
    outcome: TurnOutcome | None = None
    run: RunTelemetry | None = field(default=None, kw_only=True)
    routing_metadata: dict[str, Any] | None = field(default=None, kw_only=True)


@dataclass(slots=True)
class AgentLifecycleContext(HookContext):
    """Context for agent lifecycle observer hooks."""

    entity_name: str
    entity_type: str
    rooms: tuple[str, ...]
    matrix_user_id: str
    joined_room_ids: tuple[str, ...] = ()
    stop_reason: str | None = None


@dataclass(frozen=True, slots=True)
class TranscriptLine:
    """One thing said in a compacted conversation: who said it and the words they wrote."""

    # "user" for a message the agent was sent, "assistant" for the agent's or team's own reply.
    role: Literal["user", "assistant"]
    # A user line's sender: a Matrix ID, or a placeholder such as "unknown" when none was recorded; None for a reply.
    sender: str | None
    # The display name a user line's message carried, as the sender had it then; None when it carried none.
    display_name: str | None
    # The words without the context hooks attached to the message; not redacted.
    text: str


@dataclass(slots=True, kw_only=True)
class JudgmentCompletedContext(HookContext):
    """The content-free outcome and usage of one tool-free judgment."""

    summary: JudgmentSummary
    agent_name: str | None = None
    room_id: str | None = None
    thread_id: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApprovalRequestInfo:
    """One tool-approval card just shown to its requester."""

    # Pass this to ``decide_tool_approval``; ``approval:decided`` reports the same ID.
    approval_id: str
    card_event_id: str
    tool_name: str
    # The person who asked and alone may decide.
    requester_id: str
    # The redacted arguments the card shows, as compact JSON text.
    arguments_preview: str
    # Whether the preview omitted part of the call's arguments.
    arguments_truncated: bool
    # False when the full arguments could not be shown and the card can only be denied.
    approvable: bool
    # The auto-approval durations the card offers; empty when it offers none.
    auto_approve_minutes: tuple[int, ...]
    expires_at: datetime
    # When a scheduled call will run, if this approval is for one; None for an immediate call.
    scheduled_for: datetime | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ApprovalDecisionInfo:
    """How one tool-approval card shown in Matrix was decided."""

    approval_id: str
    card_event_id: str
    tool_name: str
    outcome: ApprovalOutcome
    reason: str | None
    # The person who decided; None when the deadline or MindRoom ended it.
    decided_by: str | None
    # Whether this decision started auto-approval for a few minutes.
    created_timed_grant: bool


@dataclass(slots=True, kw_only=True)
class ApprovalRequestedContext(HookContext):
    """Context for ``approval:requested``."""

    approval: ApprovalRequestInfo
    # The agent whose call asks; None only for a card that names none.
    agent_name: str | None
    room_id: str
    thread_id: str | None


@dataclass(slots=True, kw_only=True)
class ApprovalDecidedContext(HookContext):
    """Context for ``approval:decided``."""

    decision: ApprovalDecisionInfo
    agent_name: str | None
    room_id: str
    thread_id: str | None


@dataclass(slots=True)
class CompactionHookContext(HookContext):
    """Context for compaction lifecycle observer hooks."""

    agent_name: str
    scope: HistoryScope
    room_id: str
    thread_id: str | None
    transcript: tuple[TranscriptLine, ...]
    session_id: str
    token_count_before: int
    token_count_after: int | None
    compaction_summary: str | None
    workspace_root: Path | None = field(default=None, kw_only=True)
    kind: Literal["pre_reply", "mid_turn", "run_local", "native", "idle"] | None = field(default=None, kw_only=True)
    mode: Literal["auto", "manual"] | None = field(default=None, kw_only=True)
    summary_model: str | None = field(default=None, kw_only=True)
    compacted_at: str | None = field(default=None, kw_only=True)
    compacted_run_count: int | None = field(default=None, kw_only=True)
    requester_id: str | None = field(default=None, kw_only=True)


@dataclass(slots=True)
class ScheduleFiredContext(HookContext):
    """Context for schedule:fired hooks."""

    task_id: str
    workflow: ScheduledWorkflow
    room_id: str
    thread_id: str | None
    created_by: str | None
    message_text: str
    suppress: bool = False

    async def send_message(
        self,
        room_id: str,
        text: str,
        *,
        thread_id: str | None | _UnsetType = _UNSET,
        extra_content: dict[str, Any] | None = None,
        trigger_dispatch: bool = False,
        mentions: list[str] | None = None,
        wake_mentioned: bool = True,
        requester_id: str | None = None,
    ) -> str | None:
        """Send a Matrix message from a schedule hook and return the event ID when available."""
        # Named base call: zero-argument super() breaks in slots dataclasses.
        return await HookContext.send_message(
            self,
            room_id,
            text,
            thread_id=self.thread_id if isinstance(thread_id, _UnsetType) else thread_id,
            extra_content=extra_content,
            trigger_dispatch=trigger_dispatch,
            mentions=mentions,
            wake_mentioned=wake_mentioned,
            requester_id=requester_id,
        )


@dataclass(slots=True)
class ReactionReceivedContext(HookContext):
    """Context for reaction:received hooks."""

    room_id: str
    event_id: str
    sender_id: str
    reaction_key: str
    target_event_id: str
    thread_id: str | None
    target_run_id: str | None = field(default=None, kw_only=True)
    agent_name: str | None = field(default=None, kw_only=True)
    target_entity_name: str | None = field(default=None, kw_only=True)
    _turn_rerunner: BoundTurnRerunner | None = field(default=None, repr=False, kw_only=True)

    async def request_rerun(self, *, model_name: str | None = None) -> TurnRerunResult:
        """Request a new reply to this reaction's target without changing the original reply."""
        if self._turn_rerunner is None:
            return TurnRerunResult(status="unavailable", reason="Turn rerunner is not configured.")
        return await self._turn_rerunner(model_name=model_name)


@dataclass(slots=True)
class RoomMemberJoinedContext(HookContext):
    """Context for room:member_joined hooks."""

    agent_name: str
    room_id: str
    event_id: str
    user_id: str
    sender_id: str
    display_name: str | None
    avatar_url: str | None
    membership: str
    prev_membership: str | None


@dataclass(slots=True)
class RoomMemberLeftContext(HookContext):
    """Context for room:member_left hooks."""

    agent_name: str
    room_id: str
    event_id: str
    user_id: str
    sender_id: str
    display_name: str | None
    avatar_url: str | None
    membership: str
    prev_membership: str | None


@dataclass(slots=True)
class ConfigReloadedContext(HookContext):
    """Context for config:reloaded hooks."""

    changed_entities: tuple[str, ...]
    added_entities: tuple[str, ...]
    removed_entities: tuple[str, ...]
    plugin_changes: tuple[str, ...]


@dataclass(slots=True)
class SessionHookContext(HookContext):
    """Context for session lifecycle observer hooks."""

    agent_name: str
    scope: HistoryScope
    session_id: str
    room_id: str
    thread_id: str | None


@dataclass(slots=True)
class CustomEventContext(HookContext):
    """Context for custom plugin-emitted hook events."""

    payload: dict[str, Any]
    source_plugin: str
    room_id: str | None
    thread_id: str | None
    sender_id: str | None
    message_received_depth: int = 0


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestToolCall:
    """A tool call in a model request, with arguments as JSON text."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True, slots=True, kw_only=True)
class RequestMessage:
    """An immutable view of a request message, or a new message for a request rewrite."""

    role: Literal["system", "user", "assistant", "tool"]
    text: str = ""
    id: str = field(default_factory=lambda: str(uuid4()))
    tool_calls: tuple[RequestToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    has_media: bool = False
    is_context: bool = False


@dataclass(slots=True, kw_only=True)
class _LoopHookContext(HookContext):
    agent_name: str
    room_id: str | None
    thread_id: str | None
    requester_id: str | None
    session_id: str | None
    messages: tuple[RequestMessage, ...]
    message_received_depth: int = 0


@dataclass(slots=True, kw_only=True)
class BeforeRequestContext(_LoopHookContext):
    """The input of one model request, before a plugin chooses what to send."""

    event_name: str = EVENT_TURN_BEFORE_REQUEST
    model_name: str
    token_limit: int | None
    _count_tokens: Callable[[Sequence[RequestMessage]], Awaitable[int]] = field(repr=False)

    async def count_tokens(self, messages: Sequence[RequestMessage] | None = None) -> int:
        """Estimate the size of the request with these messages and the offered tools."""
        return await self._count_tokens(self.messages if messages is None else messages)


@dataclass(slots=True, kw_only=True)
class AfterAnswerContext(_LoopHookContext):
    """An accepted text answer and the decision whether to request more work."""

    event_name: str = EVENT_TURN_AFTER_ANSWER
    answer: str
    continuations: int
    _decision: str | Literal[False] | None = field(default=None, init=False, repr=False)

    def continue_with(self, text: str) -> None:
        """Continue the reply with an instruction to the model."""
        if not isinstance(text, str) or not text.strip():
            msg = "A continuation needs non-empty text"
            raise ValueError(msg)
        self._decision = text

    def stop(self) -> None:
        """End the reply here unless newer input is waiting."""
        self._decision = False


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolBatchCall:
    """An admitted tool call at its original batch index, with a detached snapshot of its arguments."""

    tool_call_id: str
    tool_name: str
    index: int
    arguments: Mapping[str, Any]
    paused: bool = False
    declined: bool = field(default=False, init=False)
    decline_reason: str = field(default="", init=False)
    stage: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        """Detach even nested values from the arguments used for execution."""
        object.__setattr__(self, "arguments", deepcopy(dict(self.arguments)))

    def decline(self, reason: str) -> None:
        """Decline this call with a model-facing reason; the first decline is final."""
        if not self.declined:
            object.__setattr__(self, "decline_reason", reason)
            object.__setattr__(self, "declined", True)

    def set_stage(self, stage: int) -> None:
        """Raise this call's execution stage floor to a non-negative integer."""
        if isinstance(stage, bool) or not isinstance(stage, int) or stage < 0:
            msg = "Tool call stage must be a non-negative integer"
            raise ValueError(msg)
        object.__setattr__(self, "stage", max(self.stage, stage))


@dataclass(slots=True, kw_only=True)
class ToolBeforeBatchContext(HookContext):
    """Context passed to tool:before_batch hooks after admission, before any call runs."""

    event_name: str = EVENT_TOOL_BEFORE_BATCH
    calls: tuple[ToolBatchCall, ...]
    agent_name: str
    room_id: str | None
    thread_id: str | None
    requester_id: str | None
    session_id: str | None
    message_received_depth: int = 0
    shown: bool = False


@dataclass(slots=True, kw_only=True)
class ToolBeforeCallContext(HookContext):
    """Context passed to tool:before_call hook callbacks."""

    event_name: str = EVENT_TOOL_BEFORE_CALL
    tool_name: str
    arguments: dict[str, Any]
    agent_name: str
    room_id: str | None
    thread_id: str | None
    requester_id: str | None
    session_id: str | None
    message_received_depth: int = 0
    # Whether the reply the call runs in shows it, which a turn no reply shows, such as a listening turn's, never does.
    shown: bool = False
    declined: bool = False
    decline_reason: str = ""

    def chat_preview(self) -> str | None:
        """Return the call's arguments as its reply's tool trace previews them, or None when the reply hides the call."""
        if not self.shown:
            return None
        return tool_args_chat_preview(
            self.arguments,
            tool_name=self.tool_name,
            preview_limits=self.config.defaults.tool_trace_preview.to_limits(),
        )

    def decline(self, reason: str) -> None:
        """Mark the tool call as declined with one model-facing reason."""
        self.declined = True
        self.decline_reason = reason


@dataclass(slots=True, kw_only=True)
@dataclass(frozen=True, kw_only=True)
class DelegationDispatch:
    """One resolved delegation, without the hook-context fields only an emission can fill.

    Callers resolve these facts from the live config and the arguments they already hold, then hand them to the
    policy seam, which supplies ``config``, ``runtime_paths``, and ``correlation_id`` from the turn that runs.
    """

    caller_agent_name: str
    target_agent_name: str
    operation: Literal["start", "continue", "steer"]
    task: str
    requested_model: str | None = None
    resolved_model: str | None = None
    room_id: str | None = None
    thread_id: str | None = None
    requester_id: str | None = None
    session_id: str | None = None
    subagent_id: str | None = None
    grant: str = "delegate"
    depth: int = 0
    # Authoring overrides apply only to a self-copy, so a policy can refuse a child that would inherit the caller's.
    has_persona_override: bool = False
    has_tool_override: bool = False
    dedicated_worker: bool = False
    has_fork: bool = False

    def context_kwargs(
        self,
        *,
        config: Config,
        runtime_paths: RuntimePaths,
        correlation_id: str,
    ) -> dict[str, Any]:
        """Return every field of a ``DelegationBeforeDispatchContext`` except the base hook fields."""
        return {
            "config": config,
            "runtime_paths": runtime_paths,
            "correlation_id": correlation_id,
            **asdict(self),
        }


@dataclass(slots=True, kw_only=True)
class DelegationBeforeDispatchContext(HookContext):
    """Context passed to ``delegation:before_dispatch`` hook callbacks, which decide whether one delegation runs.

    Unlike ``tool:before_call``, this sees the delegation after MindRoom resolved it: the target agent, the model the
    child will run, and the task text actually dispatched, rather than the arguments a model authored. A hook may
    ``deny()`` the dispatch or leave it alone; it cannot rewrite any field, so what a policy approves is what runs.
    """

    event_name: str = EVENT_DELEGATION_BEFORE_DISPATCH
    caller_agent_name: str
    target_agent_name: str
    operation: Literal["start", "continue", "steer"]
    task: str
    requested_model: str | None = None
    resolved_model: str | None = None
    room_id: str | None = None
    thread_id: str | None = None
    requester_id: str | None = None
    session_id: str | None = None
    subagent_id: str | None = None
    grant: str = "delegate"
    depth: int = 0
    # Authoring overrides apply only to a self-copy, so a policy can refuse a child that would inherit the caller's.
    has_persona_override: bool = False
    has_tool_override: bool = False
    dedicated_worker: bool = False
    has_fork: bool = False
    denied: bool = False
    deny_reason: str = ""

    def deny(self, reason: str) -> None:
        """Refuse this delegation with one model-facing reason, so no child is created."""
        self.denied = True
        self.deny_reason = reason


@dataclass(slots=True, kw_only=True)
class ToolAfterCallContext(HookContext):
    """Context passed to tool:after_call hook callbacks."""

    event_name: str = EVENT_TOOL_AFTER_CALL
    tool_name: str
    arguments: dict[str, Any]
    agent_name: str
    room_id: str | None
    thread_id: str | None
    requester_id: str | None
    session_id: str | None
    result: object | None
    error: BaseException | None
    blocked: bool
    duration_ms: float
    message_received_depth: int = 0
    # Whether the reply the call ran in shows it, which a turn no reply shows, such as a listening turn's, never does.
    shown: bool = False

    def chat_preview(self) -> str | None:
        """Return the call's arguments as its reply's tool trace previews them, or None when the reply hides the call."""
        if not self.shown:
            return None
        return tool_args_chat_preview(
            self.arguments,
            tool_name=self.tool_name,
            preview_limits=self.config.defaults.tool_trace_preview.to_limits(),
        )


@dataclass(slots=True, kw_only=True)
class ToolResultTransformContext(HookContext):
    """Context passed to tool:result_transform hooks: ``result`` is the text the model reads for a successful call."""

    event_name: str = EVENT_TOOL_RESULT_TRANSFORM
    tool_name: str
    arguments: dict[str, Any]
    agent_name: str
    room_id: str | None
    thread_id: str | None
    requester_id: str | None
    session_id: str | None
    result: str
    message_received_depth: int = 0
    shown: bool = False


@dataclass(slots=True, kw_only=True)
class ToolEnvironmentContext(HookContext):
    """Context passed to tool:environment hook callbacks, which change the environment of the call's shell commands."""

    event_name: str = EVENT_TOOL_ENVIRONMENT
    function_name: str
    registered_toolkit: str | None
    arguments: dict[str, Any]
    agent_name: str
    room_id: str | None
    requester_id: str | None
    message_received_depth: int = 0
    declined: bool = False
    decline_reason: str = ""
    _environment: ToolEnvironment = field(default_factory=ToolEnvironment, repr=False)

    def set_env(self, name: str, value: str) -> None:
        """Give the call's shell commands the variable ``name`` with ``value``."""
        _check_env_name(name)
        if not isinstance(value, str) or "\0" in value:
            msg = f"Environment variable {name} needs a string value without NUL characters"
            raise ValueError(msg)
        self._environment = self._environment.then(ToolEnvironment(values={name: value}))

    def unset_env(self, name: str) -> None:
        """Keep the variable ``name`` from the call's shell commands; ``PATH`` cannot be removed, only set."""
        _check_env_name(name)
        if name == "PATH":
            msg = "PATH cannot be removed, since no command would run without it; set it instead"
            raise ValueError(msg)
        self._environment = self._environment.then(ToolEnvironment(values={name: None}))

    def pass_through(self, name: str) -> None:
        """Give the call's shell commands MindRoom's own variables that ``name``, a name or glob pattern, matches."""
        _check_env_name(name)
        self._environment = self._environment.then(ToolEnvironment(pass_through=(name,)))

    def prepend_path(self, directory: str) -> None:
        """Put ``directory`` first on the call's shell commands' ``PATH``, ahead of the shell tool's own entries."""
        if (
            not isinstance(directory, str)
            or not PurePath(directory).is_absolute()
            or os.pathsep in directory
            or "\0" in directory
        ):
            msg = f"A PATH entry must be one absolute directory: {directory!r}"
            raise ValueError(msg)
        self._environment = self._environment.then(ToolEnvironment(path_prepend=(directory,)))

    def decline(self, reason: str) -> None:
        """Refuse the tool call with one model-facing reason, so it does not run."""
        self.declined = True
        self.decline_reason = reason


@dataclass(slots=True, kw_only=True)
class ContactBeforeSendContext(HookContext):
    """Context passed to contact:before_send hook callbacks, which decide whether a message may reach a contact.

    A hook leaves the message alone, replaces it with ``rewrite()``, sends it back to the agent with ``revise()``,
    or blocks it with ``deny()``.
    """

    event_name: str = EVENT_CONTACT_BEFORE_SEND
    agent_name: str
    room_id: str
    thread_id: str | None
    requester_id: str
    contact_id: str
    counterparty_id: str
    counterparty_name: str
    rules: str
    text: str
    message_received_depth: int = 0
    verdict: Literal["send", "revise", "deny"] = "send"
    feedback: str = ""

    def rewrite(self, text: str) -> None:
        """Send ``text`` instead of the agent's message; later hooks and the judge see the new text."""
        self.text = text

    def revise(self, feedback: str) -> None:
        """Send nothing and give the agent ``feedback`` so it can write a new message."""
        self.verdict = "revise"
        self.feedback = feedback

    def deny(self, reason: str) -> None:
        """Send nothing and give the agent ``reason``."""
        self.verdict = "deny"
        self.feedback = reason


# Contexts that carry their agent, room, and requester outside a message envelope.
CallHookContext = (
    _LoopHookContext
    | ToolBeforeBatchContext
    | ToolBeforeCallContext
    | ToolAfterCallContext
    | ToolResultTransformContext
    | ToolEnvironmentContext
    | ContactBeforeSendContext
)


def _check_env_name(name: str) -> None:
    if not name or any(char.isspace() or char in "=,\0" for char in name):
        msg = f"Invalid environment variable name: {name!r}"
        raise ValueError(msg)


def _intrinsic_hook_requester_id(context: HookContext) -> str | None:
    """Read the requester carried by the hook's triggering event, if any."""
    envelope = message_envelope_for_hook_context(context)
    if envelope is not None:
        return envelope.requester_id
    if isinstance(context, ScheduleFiredContext):
        return context.created_by
    if isinstance(context, ReactionReceivedContext | CustomEventContext):
        return context.sender_id
    if isinstance(context, CallHookContext | CompactionHookContext):
        return context.requester_id
    if isinstance(context, ApprovalRequestedContext):
        return context.approval.requester_id
    return context.decision.decided_by if isinstance(context, ApprovalDecidedContext) else None


def _requester_id_for_hook_send(context: HookContext, requester_id: str | None) -> str | None:
    """Preserve the intrinsic requester or validate an explicit requester on a context without one."""
    context_requester = _intrinsic_hook_requester_id(context)
    if context_requester is not None:
        if requester_id is not None and requester_id != context_requester:
            msg = "Cannot override hook context requester_id"
            raise ValueError(msg)
        return context_requester
    if requester_id is None:
        return None
    parsed = try_parse_historical_matrix_user_id(requester_id) if isinstance(requester_id, str) else None
    if parsed is None or parsed.startswith("@:"):
        msg = "Hook requester_id must be a valid Matrix user ID with a nonempty localpart"
        raise ValueError(msg)
    if (
        not is_access_checked_requester_id(parsed, context.config, context.runtime_paths)
        or is_managed_entity_id(parsed, context.config, context.runtime_paths)
        or is_historical_managed_entity_id(parsed, context.config, context.runtime_paths)
        or parsed == mindroom_user_id(context.config, context.runtime_paths)
    ):
        msg = "Hook requester_id must identify a human or configured bot account, not a managed MindRoom account"
        raise ValueError(msg)
    return parsed


def _message_received_depth_for_hook_send(context: HookContext) -> int:
    """Return the synthetic hook-chain depth to preserve on hook sends: one hop past the context's inbound depth."""
    envelope = message_envelope_for_hook_context(context)
    if envelope is not None:
        return envelope.message_received_depth + 1
    if isinstance(context, CustomEventContext | CallHookContext):
        return context.message_received_depth + 1
    return 1


def message_envelope_for_hook_context(context: HookContext) -> MessageEnvelope | None:
    """Return the message envelope carried by one hook context when present."""
    if isinstance(
        context,
        MessageReceivedContext | MessageEnrichContext | SystemEnrichContext | TurnLifecycleContext | TurnPlanContext,
    ):
        return context.envelope
    if isinstance(context, BeforeResponseContext | FinalResponseTransformContext):
        return context.draft.envelope
    if isinstance(context, AfterResponseContext):
        return context.result.envelope
    if isinstance(context, CancelledResponseContext):
        return context.info.envelope
    return None
