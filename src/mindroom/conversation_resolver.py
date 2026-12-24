"""Own conversation identity and ingress envelope assembly for inbound turns."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

from mindroom.attachments.storage import parse_attachment_ids_from_event_source
from mindroom.dispatch_source import (
    ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND,
    content_owns_per_fire_thread_root,
    is_silent_wake_content,
    per_fire_thread_root_event_id_from_content,
)
from mindroom.entity_resolution import entity_identity_registry
from mindroom.matrix.client_delivery import cached_room as matrix_cached_room
from mindroom.matrix.conversation_hydration import HYDRATED_PROMPT_WINDOW_MESSAGES
from mindroom.matrix.conversation_reads import (
    ConversationReader,
    ThreadReadMode,
    count_consecutive_agent_senders,
    projected_thread_history,
    read_reply_senders,
)
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.message_content import resolve_event_source_content
from mindroom.matrix.thread_diagnostics import is_thread_history_degraded
from mindroom.matrix.thread_fork_access import authorize_cross_room_fork_access
from mindroom.matrix.thread_forks import has_deferred_cross_room_fork, is_thread_fork_root, with_fork_prefix
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.matrix.thread_membership import (
    RelatedEventUnavailableError,
    ThreadMembershipAccess,
    ThreadMembershipLookupError,
    ThreadResolution,
    ThreadResolutionState,
    resolve_event_thread_membership,
    resolve_related_event_thread_membership,
    thread_messages_thread_membership_access,
)
from mindroom.message_target import MessageTarget
from mindroom.runtime_protocols import SupportsClientConfig  # noqa: TC001
from mindroom.thread_utils import analyze_message_mentions, local_thread_history, merge_mention_analyses

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence

    import nio
    import structlog

    from mindroom.constants import RuntimePaths
    from mindroom.dispatch_handoff import DispatchEvent, DispatchPayloadMetadata
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID
    from mindroom.matrix.media import MatrixMediaEvent
    from mindroom.matrix.relation_lookup import RelationLookup
    from mindroom.thread_utils import RoomMentionAnalysis
    from mindroom.turns.facts import IngressFacts

__all__ = [
    "ConversationResolver",
    "ConversationResolverDeps",
    "DegradedThreadHistoryError",
    "MessageContext",
    "read_fresh_thread_history",
]

# nio retries a stalled or rate-limited homeserver read without limit.
_RELATED_THREAD_LOOKUP_TIMEOUT_SECONDS = 10.0


@dataclass
class MessageContext:
    """Context extracted from a Matrix message event, in the thread its turn was decided to belong to."""

    am_i_mentioned: bool
    is_thread: bool
    thread_id: str | None
    thread_history: Sequence[ResolvedVisibleMessage]
    mentioned_agents: list[MatrixID]
    has_non_agent_mentions: bool
    requires_model_history_refresh: bool = False
    unjoined_mentioned_agents: list[MatrixID] = field(default_factory=list)
    raw_mentioned_agent_groups: tuple[tuple[MatrixID, ...], ...] = ()
    command_event_ids: frozenset[str] = frozenset()

    @property
    def mention_groups(self) -> Sequence[Sequence[MatrixID]]:
        """Keep explicit mentions grouped by the originating message."""
        return self.raw_mentioned_agent_groups or (self.mentioned_agents,)

    @property
    def all_mentioned_agents(self) -> list[MatrixID]:
        """Return message targets in their original order, without route metadata."""
        return list(dict.fromkeys(agent for group in self.mention_groups for agent in group))

    @property
    def planning_thread_history(self) -> Sequence[ResolvedVisibleMessage]:
        """Return thread history only when it is safe to use for planning decisions."""
        history = self.thread_history
        if (
            not isinstance(history, ThreadHistoryResult)
            or not history.is_full_history
            or is_thread_history_degraded(history)
        ):
            return ()
        return tuple(history)

    @property
    def planning_thread_history_unavailable(self) -> bool:
        """Return whether thread policy history degraded and must not be treated as empty."""
        if not self.is_thread:
            return False
        history = self.thread_history
        if is_thread_history_degraded(history):
            return True
        if isinstance(history, ThreadHistoryResult):
            return not history.is_full_history
        # Plain sequences have no completeness signal, so visible content must not masquerade as policy-grade history.
        return self.requires_model_history_refresh or bool(history)


@dataclass(frozen=True)
class ConversationResolverDeps:
    """Explicit collaborators for conversation resolution."""

    runtime: SupportsClientConfig
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    matrix_id: MatrixID
    conversation_reader: ConversationReader
    relations: RelationLookup
    claimed_command_events: Callable[[str, tuple[str, ...]], Awaitable[frozenset[str]]]


@dataclass(slots=True, weakref_slot=True)
class _WakeReadLane:
    """Track the latest bounded sender read while checks for this scope are active."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    started: int = 0
    senders: tuple[str, ...] | None = None


@dataclass
class ConversationResolver:
    """Resolve explicit thread context, history, mentions, and ingress envelopes."""

    deps: ConversationResolverDeps
    _wake_reads: WeakValueDictionary[tuple[int, str, str | None, int], _WakeReadLane] = field(
        default_factory=WeakValueDictionary,
        init=False,
        repr=False,
        compare=False,
    )

    def room_is_one_conversation(self, room_id: str) -> bool:
        """Return whether this agent treats the whole room as one conversation, threads included."""
        return (
            self.deps.runtime.config.get_entity_thread_mode(
                self.deps.agent_name,
                self.deps.runtime_paths,
                room_id=room_id,
            )
            == "room"
        )

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for conversation resolution"
            raise RuntimeError(msg)
        return client

    def _source_mentions(
        self,
        source: dict[str, Any],
        room: nio.MatrixRoom,
        payload_metadata: DispatchPayloadMetadata | None,
    ) -> list[RoomMentionAnalysis]:
        sources = (
            [source]
            if payload_metadata is None or payload_metadata.mention_sources is None
            else [{"content": content} for content in payload_metadata.mention_sources]
        )
        return [
            analyze_message_mentions(
                event,
                self.deps.matrix_id,
                self.deps.runtime.config,
                self.deps.runtime_paths,
                room=room,
                trust_skip_mentions=isinstance(sender := event.get("sender"), str)
                and self._sender_is_managed_entity(sender),
            )
            for event in sources
        ]

    def _mentioned_agent_names(self, mentioned_agents: Sequence[MatrixID]) -> tuple[str, ...]:
        """Return canonical entity names for mentioned managed users."""
        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        return tuple(registry.entity_name_or_username(agent_id) for agent_id in mentioned_agents)

    def pre_hydration_mentions(
        self,
        *,
        room: nio.MatrixRoom,
        event: DispatchEvent,
        payload_metadata: DispatchPayloadMetadata | None = None,
    ) -> tuple[list[MatrixID], bool]:
        """Return whom one event mentions and whether it mentions this entity, without reading conversation history."""
        mentions = merge_mention_analyses(self._source_mentions(event.source, room, payload_metadata))
        return mentions.mentioned_agents, mentions.am_i_mentioned

    def _sender_is_managed_entity(self, user_id: str) -> bool:
        """Return whether one Matrix user ID belongs to a managed entity."""
        registry = entity_identity_registry(self.deps.runtime.config, self.deps.runtime_paths)
        return registry.current_entity_name_for_user_id(user_id) is not None

    def _is_trusted_automation_fire(self, event_source: dict[str, Any]) -> bool:
        """Return whether one event is a per-fire automation delivery from a managed entity."""
        content = event_source.get("content")
        if not isinstance(content, dict) or not content_owns_per_fire_thread_root(content):
            return False
        sender = event_source.get("sender")
        return isinstance(sender, str) and self._sender_is_managed_entity(sender)

    def _trusted_automation_fire_root_event_id(
        self,
        event_source: dict[str, Any],
        event_info: EventInfo,
        *,
        fallback_root_event_id: str | None,
    ) -> str | None:
        """Return the explicit root for one trusted per-fire automation delivery."""
        if not self._is_trusted_automation_fire(event_source):
            return None
        content = event_source.get("content")
        relayed_root_event_id = (
            per_fire_thread_root_event_id_from_content(content) if isinstance(content, dict) else None
        )
        if relayed_root_event_id is not None:
            return relayed_root_event_id
        if event_info.thread_id is not None:
            return event_info.thread_id
        return fallback_root_event_id if event_info.can_be_thread_root else None

    def _is_trusted_silent_wake(self, event_source: dict[str, Any]) -> bool:
        """Return whether the source is a managed account's silent trigger or handoff."""
        content, sender = event_source.get("content"), event_source.get("sender")
        return (
            isinstance(content, dict)
            and isinstance(sender, str)
            and self._sender_is_managed_entity(sender)
            and is_silent_wake_content(content)
        )

    def build_message_target(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        reply_to_event_id: str | None,
        event_source: dict[str, Any] | None = None,
        thread_mode_override: str | None = None,
    ) -> MessageTarget:
        """Build the canonical delivery target for one outbound response."""
        config = self.deps.runtime.config
        effective_thread_mode = thread_mode_override or config.get_entity_thread_mode(
            self.deps.agent_name,
            self.deps.runtime_paths,
            room_id=room_id,
        )
        thread_start_root_event_id = None
        automation_fire_root = False
        if event_source is not None:
            event_info = EventInfo.from_event(event_source)
            if self._is_trusted_silent_wake(event_source):
                # An explicit wake target takes precedence over room mode. Never quote/root at a hidden trigger.
                return MessageTarget.resolve(room_id, event_info.thread_id or thread_id, reply_to_event_id=None)
            if event_info.can_be_thread_root and reply_to_event_id is not None:
                thread_start_root_event_id = reply_to_event_id
            automation_root_event_id = self._trusted_automation_fire_root_event_id(
                event_source,
                event_info,
                fallback_root_event_id=thread_start_root_event_id,
            )
            if automation_root_event_id is not None:
                thread_start_root_event_id = automation_root_event_id
                automation_fire_root = True
        return MessageTarget.resolve(
            room_id=room_id,
            thread_id=thread_id,
            reply_to_event_id=reply_to_event_id,
            thread_start_root_event_id=thread_start_root_event_id,
            room_mode=effective_thread_mode == "room" and not automation_fire_root,
        )

    def build_envelope(
        self,
        *,
        event: DispatchEvent | MatrixMediaEvent,
        facts: IngressFacts,
        target: MessageTarget,
        mentioned_agents: Sequence[MatrixID] = (),
        attachment_ids: Sequence[str] | None = None,
        body: str | None = None,
        active_follow_up: bool = False,
    ) -> MessageEnvelope:
        """Build the normalized inbound envelope consumed by message hooks from one turn's classified provenance."""
        from mindroom.hooks.context import MessageEnvelope  # noqa: PLC0415

        return MessageEnvelope(
            source_event_id=event.event_id,
            target=target,
            body=body or event.body,
            attachment_ids=tuple(
                attachment_ids if attachment_ids is not None else parse_attachment_ids_from_event_source(event.source),
            ),
            mentioned_agents=self._mentioned_agent_names(mentioned_agents),
            agent_name=self.deps.agent_name,
            hook_source=facts.hook_source,
            message_received_depth=facts.message_received_depth,
            dispatch_policy_source_kind=ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND if active_follow_up else None,
            origin=facts.origin,
        )

    async def coalescing_thread_id(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
    ) -> str | None:
        """Return the coalescing thread scope for one inbound event.

        Raises ``RelatedEventUnavailableError`` when the event's relation
        target is one the homeserver will not serve, and
        ``ThreadMembershipLookupError`` when the scope is unknown for now.
        """
        event_info = EventInfo.from_event(event.source)
        if self._is_trusted_silent_wake(event.source):
            return event_info.thread_id
        if self.room_is_one_conversation(room.room_id):
            return self._trusted_automation_fire_root_event_id(
                event.source,
                event_info,
                fallback_root_event_id=event.event_id,
            )
        content = event.source.get("content")
        if event_info.can_be_thread_root and isinstance(content, dict) and is_thread_fork_root(content):
            # A fork's first message continues its parent's conversation, so it is a turn in its own thread.
            return event.event_id
        resolution = await self._coalescing_thread_resolution(
            room,
            event,
            event_info,
            mode=ThreadReadMode.NONBLOCKING,
        )
        if resolution.state is ThreadResolutionState.INDETERMINATE:
            # A non-blocking read cannot prove a root in a conversation it has
            # never hydrated, and a plain reply to an unthreaded message is the
            # ordinary way to reach one. This is the one decision of the turn's
            # thread -- the batch is formed under it and dispatch never revisits
            # it -- so an unproven candidate gets the strict walk here, which
            # `ensure_hydrated` shares per conversation.
            resolution = await self._coalescing_thread_resolution(
                room,
                event,
                event_info,
                mode=ThreadReadMode.STRICT,
            )
        if resolution.state is ThreadResolutionState.THREADED:
            return resolution.thread_id
        if resolution.state is ThreadResolutionState.ROOM_LEVEL:
            return None
        msg = f"Could not resolve canonical coalescing thread for {event.event_id}"
        if isinstance(resolution.error, RelatedEventUnavailableError):
            # The event names a relation target the homeserver will not serve,
            # so no retry can place it either.
            raise RelatedEventUnavailableError(msg) from resolution.error
        if resolution.error is not None:
            raise ThreadMembershipLookupError(msg) from resolution.error
        raise ThreadMembershipLookupError(msg)

    async def _coalescing_thread_resolution(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
        event_info: EventInfo,
        *,
        mode: ThreadReadMode,
    ) -> ThreadResolution:
        """Resolve one event's coalescing membership under one read mode."""
        msg = f"Could not resolve canonical coalescing thread for {event.event_id}"
        try:
            return await resolve_event_thread_membership(
                room.room_id,
                event_info,
                access=self._thread_membership_access(
                    mode=mode,
                    requires_complete_history=True,
                ),
            )
        except RelatedEventUnavailableError as exc:
            raise RelatedEventUnavailableError(msg) from exc
        except Exception as exc:
            raise ThreadMembershipLookupError(msg) from exc

    async def resolve_related_event_thread_id_dispatch_snapshot_best_effort(
        self,
        room_id: str,
        related_event_id: str,
    ) -> str | None:
        """Return the related event's thread from local state or the homeserver, raising ``TimeoutError`` on a stall."""
        async with asyncio.timeout(_RELATED_THREAD_LOOKUP_TIMEOUT_SECONDS):
            resolution = await resolve_related_event_thread_membership(
                room_id,
                related_event_id,
                access=self._thread_membership_access(
                    mode=ThreadReadMode.NONBLOCKING,
                    # Reaction hook context wants the target's thread, not its
                    # conversation, so an incomplete page answers it just as well.
                    requires_complete_history=False,
                ),
            )
        return resolution.thread_id

    async def projected_message_run_id(self, room_id: str, event_id: str) -> str | None:
        """Read a logical message's current run ID from this principal's projection only."""
        return await self.deps.conversation_reader.store.visible_ai_run_id(room_id=room_id, event_id=event_id)

    def _thread_membership_access(
        self,
        *,
        mode: ThreadReadMode,
        requires_complete_history: bool,
    ) -> ThreadMembershipAccess:
        """Return the shared thread-membership accessors for this resolver.

        ``requires_complete_history`` has no default on purpose. A non-blocking
        read never waits, so an unhydrated conversation can only report that it
        does not know whether it holds everything. Passing ``False`` is a claim
        that the caller is content with whatever is already local, and that has
        to be written down at the call site rather than inherited by accident.
        """
        return thread_messages_thread_membership_access(
            lookup_thread_id=self.deps.relations.thread_id,
            fetch_event_info=self.deps.relations.event_info,
            fetch_thread_messages=lambda room_id, thread_id: self._read_thread_messages(
                room_id,
                thread_id,
                mode=mode,
                requires_complete_history=requires_complete_history,
            ),
            # A turn has to be answered. A reply to a message whose replies this
            # bot cannot read is answered as a reply to a plain message, which
            # starts a thread of its own, rather than held back until history
            # nobody will ever decrypt turns up.
            absence_needs_full_history=False,
        )

    async def _read_thread_messages(
        self,
        room_id: str,
        thread_id: str,
        *,
        mode: ThreadReadMode,
        requires_complete_history: bool = True,
    ) -> ThreadHistoryResult:
        """Resolve one thread read against the conversation projection.

        There are two read contracts because there were only ever two
        questions. A caller assembling a prompt must not be handed a
        conversation with a message missing from it, so it waits for the
        server; a caller serving a UI or a hook must not block on a homeserver,
        so it takes whatever is already known.

        The page is bounded by the window hydration guarantees, which is far
        above what any consumer renders -- teams cut to thirty messages -- so
        the bound removes work rather than context.
        """
        reader = self.deps.conversation_reader
        # A strict read feeds a prompt or a root proof, both of which are wrong
        # when a message is missing, so it blocks. A non-blocking read runs
        # before the turn is accepted, so it never waits on the homeserver.
        if mode is ThreadReadMode.STRICT:
            page = await reader.read_strict(
                room_id=room_id,
                thread_id=thread_id,
                limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
            )
            truncated = await reader.hydration_was_truncated(room_id=room_id, thread_id=thread_id, own_walk_only=True)
            return projected_thread_history(page, complete=not truncated)
        # A non-blocking read is still complete when the conversation was
        # already hydrated and nothing is pending -- completeness is a property
        # of what is known, not of how hard the caller was willing to work for
        # it. Claiming otherwise would send every dispatch through a redundant
        # strict re-read of a conversation it had already proven whole.
        source_degraded = requires_complete_history and await reader.may_have_unread_history(
            room_id=room_id,
            thread_id=thread_id,
        )
        page = await reader.read(
            room_id=room_id,
            thread_id=thread_id,
            limit=HYDRATED_PROMPT_WINDOW_MESSAGES,
        )
        # Two independent ways this page can fall short of the conversation.
        # `source_degraded` means local state might not have caught up yet.
        # Hydration stopping at a ceiling is not ruled out by anything a caller
        # can do: the walk already ran, it already installed its marker, and it
        # will not run again under this membership. Only the recorded flag
        # distinguishes a page that ends because the conversation does from one
        # that ends because the walk ran out of allowance.
        hydration_truncated = await reader.hydration_was_truncated(
            room_id=room_id,
            thread_id=thread_id,
            own_walk_only=True,
        )
        return projected_thread_history(
            page,
            complete=not hydration_truncated and not source_degraded,
            source_degraded=source_degraded,
        )

    async def extract_mention_context(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
        *,
        thread_id: str | None,
        payload_metadata: DispatchPayloadMetadata | None = None,
    ) -> MessageContext:
        """Resolve the event's canonical mentions without reading its thread or command claims."""
        resolved_event_source = await resolve_event_source_content(event.source, self._client())
        facts = self._source_mentions(resolved_event_source, room, payload_metadata)
        mentions = merge_mention_analyses(facts)
        return MessageContext(
            am_i_mentioned=mentions.am_i_mentioned,
            is_thread=thread_id is not None,
            thread_id=thread_id,
            thread_history=(),
            mentioned_agents=mentions.mentioned_agents,
            has_non_agent_mentions=mentions.has_non_agent_mentions,
            unjoined_mentioned_agents=mentions.unjoined_mentioned_agents,
            raw_mentioned_agent_groups=tuple(tuple(fact.raw_mentioned_agents) for fact in facts),
            requires_model_history_refresh=thread_id is not None,
        )

    async def _message_context(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
        *,
        thread_id: str | None,
        thread_history: ThreadHistoryResult | None,
        payload_metadata: DispatchPayloadMetadata | None,
    ) -> MessageContext:
        """Add planning history to the event's mentions, or keep history deferred until the lock."""
        context = await self.extract_mention_context(
            room,
            event,
            thread_id=thread_id,
            payload_metadata=payload_metadata,
        )
        if context.am_i_mentioned:
            self.deps.logger.info("Mentioned", event_id=event.event_id, room_id=room.room_id)
        if thread_history is None:
            return context
        command_event_ids: frozenset[str] = frozenset()
        if thread_history and thread_history.is_full_history and not is_thread_history_degraded(thread_history):
            # Command claims are room-wide in the journal, unlike per-bot turn records. This also covers silent replies.
            command_event_ids = await self.deps.claimed_command_events(
                room.room_id,
                tuple(msg.event_id for msg in local_thread_history(thread_history, room.room_id)),
            )
        return replace(
            context,
            command_event_ids=command_event_ids,
            thread_history=thread_history,
            requires_model_history_refresh=(
                thread_id is not None
                and (not thread_history.is_full_history or has_deferred_cross_room_fork(thread_history))
            ),
        )

    async def extract_dispatch_context(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
        *,
        thread_id: str | None,
        payload_metadata: DispatchPayloadMetadata | None = None,
        requester_id: str | None = None,
    ) -> MessageContext:
        """Extract dispatch context in the thread this turn was decided to belong to.

        The thread is an input and is never resolved again here: ingress
        decided it once, formed the batch under it, and persisted it for
        replay, and the target says which thread the source is in under the
        room's thread mode. A non-blocking read that degrades is repeated
        strictly, because planning must not take a partial read for the thread.

        Both reads stop at the first cross-room fork hop. Round trips (A->B->A)
        and incomplete foreign parents can affect planning and debounce timing,
        not authorization or the strict model history read after the lock.
        """
        history: ThreadHistoryResult | None = None
        if thread_id is not None:
            snapshot = await self._dispatch_thread_snapshot(
                room.room_id,
                thread_id,
                requester_id=requester_id,
                include_cross_room_forks=False,
            )
            history = (
                await self.fetch_thread_history(
                    room.room_id,
                    thread_id,
                    requester_id=requester_id,
                    include_cross_room_forks=False,
                )
                if is_thread_history_degraded(snapshot)
                else snapshot
            )
        return await self._message_context(
            room,
            event,
            thread_id=thread_id,
            thread_history=history,
            payload_metadata=payload_metadata,
        )

    async def extract_trusted_router_relay_context(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent,
        *,
        thread_id: str | None,
        payload_metadata: DispatchPayloadMetadata | None = None,
    ) -> MessageContext:
        """Extract minimal context for a router relay, deferring its thread read until after the lock."""
        return await self._message_context(
            room,
            event,
            thread_id=thread_id,
            thread_history=None,
            payload_metadata=payload_metadata,
        )

    async def extract_message_context(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent,
        *,
        thread_id: str | None,
        requester_id: str | None = None,
    ) -> MessageContext:
        """Extract strict context in a recorded thread, whatever the room's thread mode is now."""
        history = (
            None
            if thread_id is None
            else await self.fetch_thread_history(
                room.room_id,
                thread_id,
                requester_id=requester_id,
            )
        )
        return await self._message_context(
            room,
            event,
            thread_id=thread_id,
            thread_history=history,
            payload_metadata=None,
        )

    def cached_room(self, room_id: str) -> nio.MatrixRoom | None:
        """Return room from client cache when available."""
        client = self.deps.runtime.client
        if client is None:
            return None
        return matrix_cached_room(client, room_id)

    @asynccontextmanager
    async def turn_lookup_scope(self) -> AsyncIterator[None]:
        """Memoize related-event lookups for the lifetime of one inbound turn."""
        async with self.deps.relations.turn_scope():
            yield

    async def _with_fork_prefix(
        self,
        room_id: str,
        thread_id: str,
        *,
        mode: ThreadReadMode,
        requester_id: str | None = None,
        include_cross_room_forks: bool = True,
    ) -> ThreadHistoryResult:
        """Read a thread and, when it is a fork, put its parent chain's messages in front.

        Only the public reads do this. Membership proofs read the raw thread, or a
        reply to a parent message would be placed in the fork.
        """
        history = await self._read_thread_messages(room_id, thread_id, mode=mode)
        return await with_fork_prefix(
            history,
            room_id=room_id,
            thread_id=thread_id,
            read_thread=lambda parent_room_id, parent_id: self._read_thread_messages(
                parent_room_id,
                parent_id,
                mode=mode,
            ),
            authorize_cross_room=lambda hop: authorize_cross_room_fork_access(
                client=self.deps.runtime.client,
                config=self.deps.runtime.config,
                runtime_paths=self.deps.runtime_paths,
                hop=hop,
                requester_id=requester_id,
                nonblocking=mode is ThreadReadMode.NONBLOCKING,
            ),
            include_cross_room_forks=include_cross_room_forks,
            logger=self.deps.logger,
        )

    async def _dispatch_thread_snapshot(
        self,
        room_id: str,
        thread_id: str,
        *,
        requester_id: str | None = None,
        include_cross_room_forks: bool = True,
    ) -> ThreadHistoryResult:
        """Read one thread, and the parents it forks from, without waiting for the homeserver.

        For callers that run before a turn is accepted and must not block on
        Matrix to decide whether to look at it at all.
        """
        return await self._with_fork_prefix(
            room_id,
            thread_id,
            mode=ThreadReadMode.NONBLOCKING,
            requester_id=requester_id,
            include_cross_room_forks=include_cross_room_forks,
        )

    async def fetch_thread_history(
        self,
        room_id: str,
        thread_id: str,
        *,
        requester_id: str | None = None,
        include_cross_room_forks: bool = True,
    ) -> ThreadHistoryResult:
        """Fetch complete thread history, and the parents it forks from, from the conversation projection."""
        return await self._with_fork_prefix(
            room_id,
            thread_id,
            mode=ThreadReadMode.STRICT,
            requester_id=requester_id,
            include_cross_room_forks=include_cross_room_forks,
        )

    async def consecutive_agent_messages(self, room_id: str, thread_id: str | None, *, limit: int) -> int:
        """Count the newest agent or team messages in one conversation, looking back at most ``limit``."""
        deps = self.deps
        config = deps.runtime.config
        reader = deps.conversation_reader
        key = (id(reader), room_id, thread_id, limit)
        lane = self._wake_reads.get(key)
        if lane is None:
            lane = _WakeReadLane()
            self._wake_reads[key] = lane

        # The read already in flight is too old, even if it succeeds while this check waits.
        started_on_arrival = lane.started
        senders: Iterable[str]
        async with lane.lock:
            if lane.started > started_on_arrival and lane.senders is not None:
                senders = lane.senders
            else:
                lane.started += 1
                lane.senders = None
                senders = await read_reply_senders(reader, room_id=room_id, thread_id=thread_id, limit=limit)
                # No check was waiting before the first read, so it has nothing to share.
                if lane.started > 1:
                    lane.senders = senders = tuple(senders)
        return count_consecutive_agent_senders(senders, config, deps.runtime_paths)


class DegradedThreadHistoryError(RuntimeError):
    """A strict thread read came back degraded."""


async def read_fresh_thread_history(
    resolver: ConversationResolver,
    target: MessageTarget,
    *,
    history_thread_id: str | None = None,
    strict: bool = False,
    requester_id: str | None = None,
    include_cross_room_forks: bool = True,
) -> ThreadHistoryResult | None:
    """Read the source or locked target thread with its fork parents; ``strict`` refuses degraded history."""
    thread_id = history_thread_id or target.resolved_thread_id
    if thread_id is None:
        return None
    history = await resolver.fetch_thread_history(
        target.room_id,
        thread_id,
        requester_id=requester_id,
        include_cross_room_forks=include_cross_room_forks,
    )
    if strict and is_thread_history_degraded(history):
        raise DegradedThreadHistoryError(thread_id)
    return history
