"""Types and constants for the MindRoom hook system."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol

__all__ = [
    "BUILTIN_EVENT_NAMES",
    "EVENT_AGENT_STARTED",
    "EVENT_AGENT_STOPPED",
    "EVENT_APPROVAL_DECIDED",
    "EVENT_APPROVAL_REQUESTED",
    "EVENT_BOT_READY",
    "EVENT_COMPACTION_AFTER",
    "EVENT_COMPACTION_BEFORE",
    "EVENT_CONFIG_RELOADED",
    "EVENT_CONTACT_BEFORE_SEND",
    "EVENT_DELEGATION_BEFORE_DISPATCH",
    "EVENT_JUDGMENT_COMPLETED",
    "EVENT_MESSAGE_AFTER_RESPONSE",
    "EVENT_MESSAGE_BEFORE_RESPONSE",
    "EVENT_MESSAGE_CANCELLED",
    "EVENT_MESSAGE_ENRICH",
    "EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM",
    "EVENT_MESSAGE_RECEIVED",
    "EVENT_REACTION_RECEIVED",
    "EVENT_ROOM_MEMBER_JOINED",
    "EVENT_ROOM_MEMBER_LEFT",
    "EVENT_SCHEDULE_FIRED",
    "EVENT_SESSION_STARTED",
    "EVENT_SYSTEM_ENRICH",
    "EVENT_TOOL_AFTER_CALL",
    "EVENT_TOOL_BEFORE_BATCH",
    "EVENT_TOOL_BEFORE_CALL",
    "EVENT_TOOL_ENVIRONMENT",
    "EVENT_TOOL_RESULT_TRANSFORM",
    "EVENT_TURN_AFTER_ANSWER",
    "EVENT_TURN_BEFORE_REQUEST",
    "EVENT_TURN_ENDED",
    "EVENT_TURN_PAUSED",
    "EVENT_TURN_RESOLVE_PLAN",
    "EVENT_TURN_RESUMED",
    "EVENT_TURN_STARTED",
    "SERVICE_SCOPE_EVENTS",
    "ApprovalOutcome",
    "BoundTurnRerunner",
    "EnrichmentCachePolicy",
    "EnrichmentItem",
    "HookCallback",
    "HookMatrixAdmin",
    "HookMessageSender",
    "HookRoomStateEventsQuerier",
    "HookRoomStatePutter",
    "HookRoomStateQuerier",
    "HookRoomStateSnapshotQuerier",
    "HookScope",
    "ModelSelectionSource",
    "RegisteredHook",
    "RoomStateEvent",
    "TurnAgentMode",
    "TurnOutcome",
    "TurnPlan",
    "TurnRerunResult",
    "TurnRerunStatus",
    "WorkflowPlan",
    "default_timeout_ms_for_event",
    "format_hook_source",
    "split_hook_source",
    "validate_event_name",
]

EVENT_MESSAGE_RECEIVED = "message:received"
EVENT_MESSAGE_ENRICH = "message:enrich"
EVENT_SYSTEM_ENRICH = "system:enrich"
EVENT_MESSAGE_BEFORE_RESPONSE = "message:before_response"
EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM = "message:final_response_transform"
EVENT_MESSAGE_AFTER_RESPONSE = "message:after_response"
EVENT_MESSAGE_CANCELLED = "message:cancelled"
EVENT_AGENT_STARTED = "agent:started"
EVENT_AGENT_STOPPED = "agent:stopped"
EVENT_BOT_READY = "bot:ready"
EVENT_COMPACTION_BEFORE = "compaction:before"
EVENT_COMPACTION_AFTER = "compaction:after"
EVENT_SCHEDULE_FIRED = "schedule:fired"
EVENT_REACTION_RECEIVED = "reaction:received"
EVENT_ROOM_MEMBER_JOINED = "room:member_joined"
EVENT_ROOM_MEMBER_LEFT = "room:member_left"
EVENT_CONFIG_RELOADED = "config:reloaded"
EVENT_SESSION_STARTED = "session:started"
EVENT_TOOL_BEFORE_BATCH = "tool:before_batch"
EVENT_TOOL_BEFORE_CALL = "tool:before_call"
EVENT_TOOL_AFTER_CALL = "tool:after_call"
EVENT_TOOL_RESULT_TRANSFORM = "tool:result_transform"
EVENT_TOOL_ENVIRONMENT = "tool:environment"
EVENT_CONTACT_BEFORE_SEND = "contact:before_send"
EVENT_DELEGATION_BEFORE_DISPATCH = "delegation:before_dispatch"
EVENT_JUDGMENT_COMPLETED = "judgment:completed"
EVENT_TURN_BEFORE_REQUEST = "turn:before_request"
EVENT_TURN_AFTER_ANSWER = "turn:after_answer"
EVENT_TURN_RESOLVE_PLAN = "turn:resolve_plan"
EVENT_TURN_STARTED = "turn:started"
EVENT_TURN_PAUSED = "turn:paused"
EVENT_TURN_RESUMED = "turn:resumed"
EVENT_TURN_ENDED = "turn:ended"
EVENT_APPROVAL_REQUESTED = "approval:requested"
EVENT_APPROVAL_DECIDED = "approval:decided"

_DEFAULT_EVENT_TIMEOUT_MS: dict[str, int] = {
    EVENT_MESSAGE_RECEIVED: 15000,
    EVENT_MESSAGE_ENRICH: 2000,
    EVENT_SYSTEM_ENRICH: 2000,
    EVENT_MESSAGE_BEFORE_RESPONSE: 200,
    EVENT_MESSAGE_FINAL_RESPONSE_TRANSFORM: 200,
    EVENT_MESSAGE_AFTER_RESPONSE: 3000,
    EVENT_MESSAGE_CANCELLED: 3000,
    EVENT_REACTION_RECEIVED: 500,
    EVENT_ROOM_MEMBER_JOINED: 3000,
    EVENT_ROOM_MEMBER_LEFT: 3000,
    EVENT_SCHEDULE_FIRED: 1000,
    EVENT_AGENT_STARTED: 5000,
    EVENT_AGENT_STOPPED: 5000,
    EVENT_BOT_READY: 5000,
    EVENT_COMPACTION_BEFORE: 15000,
    EVENT_COMPACTION_AFTER: 5000,
    EVENT_CONFIG_RELOADED: 5000,
    EVENT_SESSION_STARTED: 5000,
    EVENT_TOOL_BEFORE_BATCH: 200,
    EVENT_TOOL_BEFORE_CALL: 200,
    EVENT_TOOL_AFTER_CALL: 300,
    EVENT_TOOL_RESULT_TRANSFORM: 30000,
    EVENT_TOOL_ENVIRONMENT: 200,
    EVENT_CONTACT_BEFORE_SEND: 10000,
    EVENT_DELEGATION_BEFORE_DISPATCH: 10000,
    EVENT_JUDGMENT_COMPLETED: 500,
    EVENT_TURN_BEFORE_REQUEST: 30000,
    EVENT_TURN_AFTER_ANSWER: 30000,
    EVENT_TURN_RESOLVE_PLAN: 250,
    EVENT_TURN_STARTED: 2000,
    EVENT_TURN_PAUSED: 3000,
    EVENT_TURN_RESUMED: 2000,
    EVENT_TURN_ENDED: 3000,
    EVENT_APPROVAL_REQUESTED: 3000,
    EVENT_APPROVAL_DECIDED: 3000,
}
BUILTIN_EVENT_NAMES = frozenset(_DEFAULT_EVENT_TIMEOUT_MS)
_RESERVED_EVENT_NAMESPACES = frozenset(name.split(":", 1)[0] for name in _DEFAULT_EVENT_TIMEOUT_MS)
_EVENT_NAME_PATTERN = re.compile(r"^[a-z0-9_.-]+(:[a-z0-9_.-]+)+$")
_DEFAULT_CUSTOM_EVENT_TIMEOUT_MS = 1000

type HookScope = Literal["agent", "room", "service"] | None
# The events one process emits once for itself, where a hook may take the service scope.
SERVICE_SCOPE_EVENTS = frozenset({EVENT_BOT_READY, EVENT_CONFIG_RELOADED})

EnrichmentCachePolicy = Literal["stable", "volatile"]


type ModelSelectionSource = Literal["explicit", "thread", "room", "planned", "room_config", "agent"]
type TurnAgentMode = Literal["standard", "minimal"]
type TurnRerunStatus = Literal[
    "scheduled",
    "unavailable",
    "not_found",
    "unauthorized",
    "not_latest",
    "not_regenerable",
    "invalid_model",
    "unsupported_target",
    "duplicate",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkflowPlan:
    """Run one saved workflow directly to produce this turn's reply."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    max_cost_usd: float | None = None


@dataclass(frozen=True, slots=True)
class TurnPlan:
    """A proposal for this turn only; routing metadata is opaque to the model and Matrix."""

    model_name: str | None = None
    agent_mode: TurnAgentMode | None = None
    routing_metadata: dict[str, Any] = field(default_factory=dict)
    workflow: WorkflowPlan | None = None


@dataclass(frozen=True, slots=True)
class TurnRerunResult:
    """Whether the bound reaction scheduled a new reply, not whether the reply finished."""

    status: TurnRerunStatus
    agent_name: str | None = None
    rerun_id: str | None = None
    reason: str | None = None

    @property
    def accepted(self) -> bool:
        """Return whether a rerun was scheduled."""
        return self.status == "scheduled"


class BoundTurnRerunner(Protocol):
    """Schedule a new reply to the turn a single reaction targeted."""

    def __call__(self, *, model_name: str | None = None) -> Awaitable[TurnRerunResult]:
        """Request the bound rerun, optionally with a configured model reference."""


class ApprovalOutcome(StrEnum):
    """How a tool approval ended, as ``approval:decided`` reports it."""

    APPROVED = "approved"
    DENIED = "denied"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class TurnOutcome(StrEnum):
    """How a turn ended, as ``turn:ended`` reports it."""

    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


def format_hook_source(plugin_name: str, event_name: str) -> str:
    """Return one serialized hook provenance tag."""
    return f"{plugin_name}:{event_name}"


def split_hook_source(hook_source: str | None) -> tuple[str | None, str | None]:
    """Return ``(plugin_name, event_name)`` from one serialized hook provenance tag."""
    if not isinstance(hook_source, str):
        return None, None
    plugin_name, _, source_event_name = hook_source.partition(":")
    if not plugin_name or not source_event_name:
        return None, None
    return plugin_name, source_event_name


class HookMessageSender(Protocol):
    """Async sender protocol used by hook contexts for Matrix relays."""

    def __call__(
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
    ) -> Awaitable[str | None]:
        """Send one hook-originated Matrix message.

        ``mentions`` lists every Matrix user ID the message mentions, so names in its text mention nobody else, and
        ``wake_mentioned=False`` keeps every agent it mentions from being activated by that mention.
        """


class HookMatrixAdmin(Protocol):
    """Matrix administration and local room retention exposed to hook contexts."""

    def retain_room(self, room_id: str) -> None:
        """Persist a plugin-owned room for the bound invite-accepting entity.

        This synchronous local operation changes no Matrix membership and raises
        ``OSError`` if retention cannot be persisted.
        """

    async def resolve_alias(self, alias: str) -> str | None:
        """Resolve one room alias into a room ID when it exists."""

    async def get_joined_rooms(self) -> list[str] | None:
        """Return the bound account's joined rooms, or ``None`` when unavailable."""

    async def create_room(
        self,
        *,
        name: str,
        alias_localpart: str | None = None,
        topic: str | None = None,
        power_user_ids: list[str] | None = None,
    ) -> str | None:
        """Create one room and return the room ID on success."""

    async def invite_user(self, room_id: str, user_id: str) -> bool:
        """Invite one user into one room."""

    async def force_join_user(self, room_id: str, user_id: str) -> bool:
        """Join one local user to one room through the homeserver admin API."""

    async def kick_user(self, room_id: str, user_id: str, *, reason: str | None = None) -> bool:
        """Kick one joined user from one room."""

    async def get_room_members(self, room_id: str) -> set[str] | None:
        """Return joined members for one room, or ``None`` when the fetch fails."""

    async def get_profile_avatar(self, user_id: str) -> str | None:
        """Return one user's Matrix avatar content URI, or ``None`` when unavailable."""

    async def get_room_state_event(
        self,
        room_id: str,
        event_type: str,
        state_key: str,
    ) -> tuple[bool, dict[str, Any] | None]:
        """Return ``(readable, content)`` for one state event.

        ``(True, None)`` means the homeserver confirmed that the event is
        missing. ``(False, None)`` means the read failed and callers must not
        infer that the event is absent.
        """

    async def add_room_to_space(self, space_room_id: str, room_id: str) -> bool:
        """Link one room into one Space."""

    async def put_room_state(
        self,
        room_id: str,
        event_type: str,
        state_key: str,
        content: dict[str, Any],
    ) -> bool:
        """Write one room state event."""


@dataclass(frozen=True, slots=True)
class RoomStateEvent:
    """Matrix room state with its homeserver-supplied sender and optional event metadata."""

    event_type: str
    state_key: str
    sender: str
    content: dict[str, Any]
    event_id: str | None = None
    origin_server_ts: int | None = None


type HookRoomStateEventsQuerier = Callable[[str, str], Awaitable[dict[str, RoomStateEvent] | None]]
type HookRoomStateSnapshotQuerier = Callable[
    [str, tuple[str, ...]],
    Awaitable[dict[str, dict[str, RoomStateEvent]] | None],
]
type HookRoomStateQuerier = Callable[
    [str, str, str | None],
    Awaitable[dict[str, Any] | None],
]
type HookRoomStatePutter = Callable[
    [str, str, str, dict[str, Any]],
    Awaitable[bool],
]


class HookCallback(Protocol):
    """Async callback protocol implemented by hook functions."""

    def __call__(self, ctx: object) -> Awaitable[object | None]:
        """Run the hook callback."""


@dataclass(frozen=True, slots=True)
class EnrichmentItem:
    """One structured enrichment entry rendered into the model-facing prompt."""

    key: str
    text: str
    cache_policy: EnrichmentCachePolicy = "volatile"
    persist: bool = True
    minimal_required: bool = False


@dataclass(frozen=True, slots=True)
class RegisteredHook:
    """One compiled hook entry in the immutable registry snapshot."""

    plugin_name: str
    hook_name: str
    event_name: str
    priority: int
    timeout_ms: int | None
    callback: HookCallback
    settings: dict[str, Any]
    plugin_order: int
    source_lineno: int
    agents: tuple[str, ...] | None
    rooms: tuple[str, ...] | None
    required: bool = False
    scope: HookScope = "agent"


def default_timeout_ms_for_event(event_name: str) -> int:
    """Return the default timeout for one event name."""
    return _DEFAULT_EVENT_TIMEOUT_MS.get(event_name, _DEFAULT_CUSTOM_EVENT_TIMEOUT_MS)


def validate_event_name(event_name: str, *, allow_builtin: bool = True) -> str:
    """Validate and normalize a hook name, allowing only custom names when emitting a custom event."""
    normalized = event_name.strip()
    if allow_builtin and normalized in BUILTIN_EVENT_NAMES:
        return normalized
    if not _EVENT_NAME_PATTERN.fullmatch(normalized):
        msg = f"Invalid hook event name: {event_name!r}"
        raise ValueError(msg)

    namespace = normalized.split(":", 1)[0]
    if namespace in _RESERVED_EVENT_NAMESPACES:
        msg = f"Custom hook event uses reserved namespace: {event_name!r}"
        raise ValueError(msg)
    return normalized
