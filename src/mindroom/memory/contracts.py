"""Storage-independent memory provider contract and per-operation facts."""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.types import HookRoomStateEventsQuerier, HookRoomStateSnapshotQuerier, RoomStateEvent
    from mindroom.memory.shared import MemoryEntrypointContext, MemoryResult, MemorySearchOutcome
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_origin import TurnOrigin

__all__ = [
    "MemoryAddResult",
    "MemoryBackendUnavailableError",
    "MemoryCallContext",
    "MemoryCapabilities",
    "MemoryDeliveryAuthorizationContext",
    "MemoryDeliveryAuthorizer",
    "MemoryExposure",
    "MemoryOperation",
    "MemoryPolicyError",
    "MemoryProvider",
    "MemoryReplyBinding",
]


@dataclass(frozen=True)
class MemoryCapabilities:
    """Optional operations the provider supports."""

    stores_conversations: bool = False
    supports_entrypoint_context: bool = False
    supports_scope_hint: bool = False
    requires_delivery_authorization: bool = False


@dataclass(frozen=True)
class MemoryAddResult:
    """A write outcome, with safe editable matches if the provider declined a similar write."""

    status: Literal["created", "updated", "duplicate", "similar"]
    similar: tuple[MemoryResult, ...] = ()


@dataclass(frozen=True)
class MemoryExposure:
    """An opaque, non-secret provider reference to a contribution to the reply."""

    backend: str
    token: str


@dataclass(frozen=True, kw_only=True)
class MemoryReplyBinding:
    """Identity of the root Matrix reply, not of a team member or delegated caller."""

    selector: str
    caller: str
    members: tuple[str, ...]
    sender_id: str
    room_id: str
    thread_id: str | None
    turn_id: str
    origin: TurnOrigin
    protected_callers: tuple[str, ...] = ()

    @property
    def requester_id(self) -> str:
        """The admitted requester, never the approver of a resumed turn."""
        return self.origin.requester_id


@dataclass(frozen=True, kw_only=True)
class MemoryDeliveryAuthorizationContext(MemoryReplyBinding):
    """One Matrix send attempt with immutable contributions and live readers for its destination."""

    exposures: tuple[MemoryExposure, ...]
    _events_reader: HookRoomStateEventsQuerier | None = field(default=None, repr=False, compare=False)
    _snapshot_reader: HookRoomStateSnapshotQuerier | None = field(default=None, repr=False, compare=False)

    async def query_room_state_events(self, event_type: str) -> dict[str, RoomStateEvent] | None:
        """Read live state for the destination; unavailable state is not an empty result."""
        return await self._events_reader(self.room_id, event_type) if self._events_reader is not None else None

    async def query_room_state_snapshot(
        self,
        event_types: Sequence[str],
    ) -> dict[str, dict[str, RoomStateEvent]] | None:
        """Read the requested types together in one live room-state snapshot."""
        return (
            await self._snapshot_reader(self.room_id, tuple(event_types)) if self._snapshot_reader is not None else None
        )


@runtime_checkable
class MemoryDeliveryAuthorizer(Protocol):
    """Optional provider protocol required only when delivery authorization is enabled."""

    @abstractmethod
    async def authorize_delivery(self, ctx: MemoryDeliveryAuthorizationContext) -> None:
        """Allow this attempt, or raise MemoryPolicyError to deny it permanently."""
        raise NotImplementedError


MemoryOperation = Literal[
    "add",
    "search",
    "list_all",
    "get",
    "update",
    "delete",
    "store_conversation",
    "load_entrypoint_context",
]


@dataclass(frozen=True, kw_only=True)
class MemoryCallContext:
    """Facts supplied for one operation, separate from the shared backend instance."""

    backend: str
    caller: str | tuple[str, ...]
    operation: MemoryOperation
    config: Config
    runtime_paths: RuntimePaths
    identity: ToolExecutionIdentity | None
    session_id: str | None
    requester_id: str | None
    team_name: str | None = None
    scope: str | None
    room_state_events_querier: HookRoomStateEventsQuerier | None
    room_state_snapshot_querier: HookRoomStateSnapshotQuerier | None = None
    turn_id: str | None = None
    _exposures: list[MemoryExposure] | None = field(default=None, repr=False, compare=False)
    _frozen_exposures: tuple[MemoryExposure, ...] | None = field(default=None, repr=False, compare=False)

    @property
    def exposures(self) -> tuple[MemoryExposure, ...] | None:
        """Return a snapshot of this reply's contributions, or None when there is no reply ledger."""
        return tuple(self._exposures) if self._exposures is not None else self._frozen_exposures

    @property
    def agent_name(self) -> str | None:
        """Return the individual caller, never a member chosen from a team."""
        return self.caller if isinstance(self.caller, str) else None

    @property
    def room_id(self) -> str | None:
        """Return the execution room, if known."""
        return self.identity.room_id if self.identity is not None else None

    @property
    def thread_id(self) -> str | None:
        """Prefer the resolved thread over the source thread."""
        return (self.identity.resolved_thread_id or self.identity.thread_id) if self.identity is not None else None

    async def query_room_state_events(self, room_id: str, event_type: str) -> dict[str, RoomStateEvent] | None:
        """Read current state; absence of a reader is distinct from an empty result."""
        if self.room_state_events_querier is None:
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

    def expose(self, token: str) -> None:
        """Record one contribution when this operation belongs to a reply."""
        if self._exposures is not None:
            self._exposures.append(MemoryExposure(self.backend, token))


class MemoryProvider(Protocol):
    """A ready, concurrent-use memory provider."""

    @property
    @abstractmethod
    def context_label(self) -> str:
        """Label recalled memories in the prompt."""

    @property
    @abstractmethod
    def capabilities(self) -> MemoryCapabilities:
        """Declare optional operations the host may invoke."""

    @abstractmethod
    async def add(
        self,
        ctx: MemoryCallContext,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryAddResult:
        """Process an explicit write, including any provider-specific duplicate check."""

    @abstractmethod
    async def search(
        self,
        ctx: MemoryCallContext,
        query: str,
        *,
        limit: int,
        editable: bool = False,
        recall: bool = False,
    ) -> MemorySearchOutcome:
        """Return visible, ranked matches, filtered before applying the limit."""

    @abstractmethod
    async def list_all(self, ctx: MemoryCallContext, *, limit: int) -> list[MemoryResult]:
        """List up to the requested number of visible memories."""

    @abstractmethod
    async def get(self, ctx: MemoryCallContext, memory_id: str) -> MemoryResult | None:
        """Return one visible memory or None for a miss."""

    @abstractmethod
    async def update(self, ctx: MemoryCallContext, memory_id: str, content: str) -> None:
        """Replace an editable memory's content."""

    @abstractmethod
    async def delete(self, ctx: MemoryCallContext, memory_id: str) -> None:
        """Delete an editable memory."""

    @abstractmethod
    async def store_conversation(self, ctx: MemoryCallContext, messages: list[dict[str, str]]) -> None:
        """Process a completed conversation's redacted role and content pairs."""

    @abstractmethod
    async def load_entrypoint_context(self, ctx: MemoryCallContext) -> MemoryEntrypointContext:
        """Return stable context safe to reuse in the session preamble."""

    @abstractmethod
    async def aclose(self) -> None:
        """Release this instance's resources."""


class MemoryPolicyError(RuntimeError):
    """The provider refused the operation."""

    def __init__(self) -> None:
        super().__init__("Memory access denied.")


class MemoryBackendUnavailableError(RuntimeError):
    """The selected provider could not serve the operation."""

    def __init__(self) -> None:
        super().__init__("Memory backend unavailable.")
