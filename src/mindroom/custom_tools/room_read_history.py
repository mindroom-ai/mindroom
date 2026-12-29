"""Requester history windows for Matrix tools, resolved against one room-state snapshot."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import nio

from mindroom.logging_config import get_logger
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.conversation_reads import complete_thread_history
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import VISIBLE_MESSAGE_EVENT_TYPES
from mindroom.matrix.history_visibility import (
    RoomHistoryState,
    filter_event_ids,
    is_valid_history_timestamp,
    read_authorization_room_state,
    read_event_timestamp,
    read_event_timestamp_result,
)
from mindroom.matrix.thread_forks import thread_fork_reference
from mindroom.matrix_content_keys import THREAD_SUMMARY_CONTENT_KEY
from mindroom.matrix_filtered_state import AUTHORIZATION_STATE_TYPES, read_filtered_room_state
from mindroom.requester_identity import equivalent_requester_ids, is_human_requester_id, is_persisted_managed_entity_id
from mindroom.thread_tags import THREAD_TAGS_EVENT_TYPE, parse_thread_tag_state_key

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.thread_history_result import ThreadHistoryResult
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = [
    "HISTORY_SCOPED_STATE_TYPES",
    "RoomReadHistoryWindow",
    "is_thread_summary_content",
    "read_history_scoped_state_content",
    "read_room_history_window",
]

HISTORY_SCOPED_STATE_TYPES = frozenset({THREAD_TAGS_EVENT_TYPE, "io.mindroom.thread.tags"})
_FULL_HISTORY = frozenset({"shared", "world_readable"})
_MAX_SUMMARY_FORK_DEPTH = 8
logger = get_logger(__name__)


def _history_scoped_thread_id(event: Mapping[str, Any]) -> str | None:
    """Extract the root from per-tag keys and older state keyed directly by a thread ID."""
    state_key = event.get("state_key")
    if event.get("type") not in HISTORY_SCOPED_STATE_TYPES or not isinstance(state_key, str):
        return None
    parsed = parse_thread_tag_state_key(state_key)
    return parsed[0] if parsed is not None else state_key


def is_thread_summary_content(content: object) -> bool:
    """Recognize a derived summary in original or replacement message content."""
    if not isinstance(content, Mapping):
        return False
    replacement = content.get("m.new_content")
    return THREAD_SUMMARY_CONTENT_KEY in content or (
        isinstance(replacement, Mapping) and THREAD_SUMMARY_CONTENT_KEY in replacement
    )


def _summary_thread(content: object) -> str | None:
    relation = content.get("m.relates_to") if isinstance(content, Mapping) else None
    if isinstance(relation, Mapping) and relation.get("rel_type") == "m.thread":
        root = relation.get("event_id")
        return root if isinstance(root, str) and root else None
    return None


async def _membership_cutoffs(
    context: ToolRuntimeContext,
    room_id: str,
    state: RoomHistoryState,
    *,
    for_requester: bool = False,
) -> tuple[int | None, int | None]:
    config, paths = context.current_config, context.runtime_paths
    requester = context.requester_id
    requester_scoped = for_requester or (requester is not None and is_human_requester_id(requester, config, paths))
    if requester_scoped:
        members = (
            state.joined_members.keys() & equivalent_requester_ids(requester, config, paths) if requester else set()
        )
    else:
        members = {
            user_id
            for user_id in state.joined_members
            if user_id != context.client.user_id
            and is_human_requester_id(user_id, config, paths)
            and not is_persisted_managed_entity_id(user_id, config, paths)
        }
        if not members and context.client.user_id in state.joined_members:
            members = {context.client.user_id}
    joined, invited = [], []
    for user_id in sorted(members):
        try:
            history = await state.history_for(context.client, room_id, user_id)
        except Exception:
            if not requester_scoped:
                return None, None  # Every joined human must be able to read an automation's inputs.
            continue  # Another joined equivalent ID can independently prove access.
        assert history is not None
        if (since := history.since("joined")) is not None:
            joined.append(since)
        if (since := history.since("invited")) is not None:
            invited.append(since)
    combine = min if requester_scoped else max
    return (combine(joined), combine(invited)) if joined and invited else (None, None)


@dataclass(slots=True, repr=False)
class RoomReadHistoryWindow:
    """One tool call's visibility filter, caching membership walks only when a cutoff is needed."""

    _context: ToolRuntimeContext
    _room_id: str
    _state: RoomHistoryState | None
    _for_requester: bool = field(default=False, kw_only=True)
    _cutoffs: tuple[int | None, int | None] | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _event_allowed: dict[str, bool] = field(default_factory=dict)
    _authorized_event_sources: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    _replacement_originals: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    _thread_allowed: dict[str, bool] = field(default_factory=dict)

    @property
    def policy_loaded(self) -> bool:
        """Whether room state establishes an explicit policy or the default shared policy."""
        return self._state is not None and self._state.has_visibility_policy

    @property
    def is_unrestricted(self) -> bool:
        """Whether lookups made solely to verify a target's timestamp can be skipped."""
        return (
            self._state is not None and self._state.visibility in _FULL_HISTORY and self._state.has_initial_visibility
        )

    @property
    def has_predecessor(self) -> bool:
        """Whether room searches may include predecessor-room results."""
        return self._state is not None and self._state.has_predecessor

    async def allows_timestamp(self, timestamp: object) -> bool:
        """Return whether the timestamp is valid and within the requester's view."""
        if self._state is None or not is_valid_history_timestamp(timestamp):
            return False
        visibility = self._state.visibility
        policy = self._state.visibility_event
        if policy is not None and timestamp <= policy["origin_server_ts"]:
            visibility = "joined"  # A tie does not prove the event came after a relaxation.
        if visibility in _FULL_HISTORY:
            # This also preserves reads by owners who are only invited to their shared-history contact room.
            return True
        async with self._lock:
            if self._cutoffs is None:
                self._cutoffs = await _membership_cutoffs(
                    self._context,
                    self._room_id,
                    self._state,
                    for_requester=self._for_requester,
                )
        joined, invited = self._cutoffs
        since = invited if visibility == "invited" else joined
        return since is not None and since <= timestamp

    async def _allows_state_event(self, event: Mapping[str, Any]) -> bool:
        """Gate thread content in current room state; ordinary room metadata is not history."""
        if not isinstance(event, Mapping):
            return False
        if event.get("type") not in HISTORY_SCOPED_STATE_TYPES:
            return True
        return await self.allows_timestamp(event.get("origin_server_ts")) and (
            self.is_unrestricted
            or ((root := _history_scoped_thread_id(event)) is not None and await self.allows_event(root))
        )

    async def filter_state_events(self, events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep visible state in input order, verifying eligible thread roots in one batch."""
        if self._state is None or self.is_unrestricted:
            return [event for event in events if await self._allows_state_event(event)]
        candidates = []
        roots = []
        for event in events:
            if not isinstance(event, dict):
                continue
            root = None
            if event.get("type") in HISTORY_SCOPED_STATE_TYPES:
                root = _history_scoped_thread_id(event)
                if root is None or not await self.allows_timestamp(event.get("origin_server_ts")):
                    continue
                roots.append(root)
            candidates.append((event, root))
        allowed_roots = await filter_event_ids(roots, self.allows_event)
        return [event for event, root in candidates if root is None or root in allowed_roots]

    async def allows_event(self, event_id: str) -> bool:
        """Verify one event's timestamp, caching the result within this tool call."""
        if self._state is None:
            return False
        if self.is_unrestricted:
            return True
        if event_id not in self._event_allowed:
            self._event_allowed[event_id] = await self._read_event_visibility(event_id)
        return self._event_allowed[event_id]

    async def _read_event_visibility(self, event_id: str) -> bool:
        timestamp = await read_event_timestamp(self._context.client, self._room_id, event_id)
        return await self.allows_timestamp(timestamp)

    async def readable_event_info(self, event_id: str) -> EventInfo | None:
        """Return relations only after authorizing the event and its source history."""
        source = await self.authorized_event_source(event_id)
        return EventInfo.from_event(source) if source is not None else None

    async def authorized_event_source(self, event_id: str) -> dict[str, Any] | None:
        """Return the decrypted original after checking its history visibility."""
        if self._state is None:
            return None
        if event_id not in self._authorized_event_sources:
            source = await self._read_readable_event_source(event_id, allow_redacted=True)
            if source is not None and event_id not in self._event_allowed:
                self._event_allowed[event_id] = await self.allows_timestamp(source.get("origin_server_ts"))
            self._authorized_event_sources[event_id] = (
                source if source is not None and await self.allows_raw_event(source) else None
            )
        return self._authorized_event_sources[event_id]

    async def allows_raw_event(self, event: object) -> bool:
        """Verify a raw event and the history it depends on."""
        return await self._allows_raw_event(event, allow_replacement=True)

    async def allows_fetched_event(self, response: nio.RoomGetEventResponse) -> bool:
        """Authorize an already fetched target, decrypting it when its relations must be checked."""
        source = (
            response.event.source
            if self.is_unrestricted
            else self._readable_event_source(response, allow_redacted=True)
        )
        return await self.allows_raw_event(source)

    async def _allows_raw_event(self, event: object, *, allow_replacement: bool) -> bool:
        if (
            not isinstance(event, Mapping)
            or ("room_id" in event and event["room_id"] != self._room_id)
            or not await self.allows_timestamp(event.get("origin_server_ts"))
            or not await self._allows_state_event(event)
        ):
            return False
        if self.is_unrestricted or not isinstance(content := event.get("content"), Mapping):
            return True
        relation = content.get("m.relates_to")
        if isinstance(relation, Mapping) and relation.get("rel_type") == "m.replace":
            target = relation.get("event_id")
            if not allow_replacement or not isinstance(target, str):
                return False
            original = await self._read_replacement_original(target)
            if original is None or not await self._allows_raw_event(original, allow_replacement=False):
                return False
            # The outer replacement relates to the original notice, not to the thread itself.
            return not is_thread_summary_content(content) or (
                await self._allows_summary(_summary_thread(original.get("content")))
                and (not (root := _summary_thread(content.get("m.new_content"))) or await self._allows_summary(root))
            )
        return not is_thread_summary_content(content) or await self._allows_summary(_summary_thread(content))

    async def _read_replacement_original(self, event_id: str) -> dict[str, Any] | None:
        if event_id not in self._replacement_originals:
            self._replacement_originals[event_id] = await self._read_readable_event_source(event_id)
        return self._replacement_originals[event_id]

    async def _allows_summary(
        self,
        thread_id: str | None,
        messages: ThreadHistoryResult | None = None,
        *,
        seen: frozenset[str] = frozenset(),
    ) -> bool:
        if thread_id is None or thread_id in seen or len(seen) >= _MAX_SUMMARY_FORK_DEPTH:
            return False
        if not seen and thread_id in self._thread_allowed:
            return self._thread_allowed[thread_id]
        allowed = False
        # A complete loaded history proves the root's timestamp in _allows_thread.
        if messages is not None or await self.allows_event(thread_id):
            try:
                if messages is None:
                    messages = await complete_thread_history(
                        self._context.conversation_reader,
                        self._room_id,
                        thread_id,
                    )
                allowed = messages.is_full_history and await self._allows_thread(thread_id, messages, seen)
            except Exception:
                # Unavailable history cannot justify exposing a derived title.
                allowed = False
        # Ancestor checks have a different depth budget and must not reuse or populate the top-level cache.
        if not seen:
            self._thread_allowed[thread_id] = allowed
        return allowed

    async def sanitize_event(self, event: dict[str, Any]) -> dict[str, Any]:
        """Remove predecessor content and bundled events the requester cannot read."""
        raw = event.get("unsigned")
        if not isinstance(raw, dict):
            return event
        unsigned = raw.copy()
        if {"prev_content", "prev_sender"} & raw.keys() and not self.is_unrestricted:
            replaced = raw.get("replaces_state")
            if not isinstance(replaced, str) or not await self.allows_event(replaced):
                unsigned.pop("prev_content", None)
                unsigned.pop("prev_sender", None)
        if isinstance(redaction := raw.get("redacted_because"), dict):
            if await self.allows_raw_event(redaction):
                unsigned["redacted_because"] = await self.sanitize_event(redaction)
            else:
                unsigned.pop("redacted_because")
        if isinstance(relations := raw.get("m.relations"), dict):
            unsigned["m.relations"] = await self._sanitize_relations(relations)
        return {**event, "unsigned": unsigned}

    async def _sanitize_relations(self, relations: dict[str, Any]) -> dict[str, Any]:
        visible = {}
        for kind, raw_value in relations.items():
            value = raw_value
            if isinstance(value, dict):
                if kind == "m.thread":
                    value = await self._sanitize_thread_bundle(value)
                    if value is None:
                        continue
                elif kind == "m.replace" or (
                    not self.is_unrestricted and {"origin_server_ts", "content"} & value.keys()
                ):
                    if not await self.allows_raw_event(value):
                        continue
                    value = await self.sanitize_event(value)
            visible[kind] = value
        return visible

    async def _sanitize_thread_bundle(self, bundle: dict[str, Any]) -> dict[str, Any] | None:
        visible = bundle.copy()
        for key in ("latest_event", "io.mindroom.title", "io.mindroom.latest_reply"):
            if key not in bundle:
                continue
            entry = bundle[key]
            if isinstance(entry, dict) and await self.allows_raw_event(entry):
                visible[key] = await self.sanitize_event(entry)
            elif key == "latest_event":
                return None
            else:
                del visible[key]
        return visible

    async def allows_thread(
        self,
        thread_id: str,
        messages: Sequence[ResolvedVisibleMessage],
        *,
        allow_redacted_root: bool = False,
    ) -> bool:
        """Verify a complete thread, optionally accepting a visible redacted root for moves."""
        return await self._allows_thread(thread_id, messages, frozenset(), allow_redacted_root=allow_redacted_root)

    async def _allows_thread(
        self,
        thread_id: str,
        messages: Sequence[ResolvedVisibleMessage],
        seen: frozenset[str],
        *,
        allow_redacted_root: bool = False,
    ) -> bool:
        if self.is_unrestricted:
            return True
        for message in messages:
            if not await self._allows_message_source(message):
                return False
        root = next((message for message in messages if message.event_id == thread_id), None)
        if root is None:
            return allow_redacted_root and await self._allows_redacted_root(thread_id)
        contents = [root.content]
        if root.edited_timestamp is not None:
            original = await self._original_root_content(thread_id)
            if original is None:
                return False
            contents.append(original)
        parents = {
            reference.thread_id
            for content in contents
            if (reference := thread_fork_reference(content)) is not None
            and reference.resolved_room_id(self._room_id) == self._room_id
        }
        for parent_id in sorted(parents):
            if not await self._allows_summary(parent_id, seen=seen | {thread_id}):
                return False
        return True

    async def _allows_redacted_root(self, thread_id: str) -> bool:
        """Verify the root omitted by the projection without trying to recover its content."""
        response = await self._fetch_event(thread_id)
        return (
            response is not None
            and isinstance(response.event, nio.RedactedEvent)
            and response.event.event_id == thread_id
            and await self.allows_raw_event(response.event.source)
        )

    async def _original_root_content(self, thread_id: str) -> dict[str, Any] | None:
        """An edit can omit the fork marker; only readable original content can prove it was absent."""
        source = await self._read_replacement_original(thread_id)
        if source is None or source.get("type") not in VISIBLE_MESSAGE_EVENT_TYPES:
            return None
        content = source.get("content")
        return content if isinstance(content, dict) and content else None

    async def _read_readable_event_source(
        self,
        event_id: str,
        *,
        allow_redacted: bool = False,
    ) -> dict[str, Any] | None:
        response = await self._fetch_event(event_id)
        if response is None:
            return None
        source = self._readable_event_source(response, allow_redacted=allow_redacted)
        return source if source is not None and source.get("event_id") == event_id else None

    async def _fetch_event(self, event_id: str) -> nio.RoomGetEventResponse | None:
        try:
            response = await self._context.client.room_get_event(self._room_id, event_id)
        except Exception:
            return None
        return response if isinstance(response, nio.RoomGetEventResponse) else None

    def _readable_event_source(
        self,
        response: nio.RoomGetEventResponse,
        *,
        allow_redacted: bool,
    ) -> dict[str, Any] | None:
        event = response.event
        source = getattr(event, "source", None)
        if not isinstance(source, dict) or source.get("room_id", self._room_id) != self._room_id:
            return None
        if isinstance(event, nio.MegolmEvent) and not event.room_id:
            event.room_id = self._room_id
        clear = readable_event(self._context.client, event)
        if clear is None or (not allow_redacted and isinstance(clear, nio.RedactedEvent)):
            return None
        source = clear.source
        return source if isinstance(source, dict) and source.get("room_id", self._room_id) == self._room_id else None

    async def filter_messages(self, history: ThreadHistoryResult) -> list[ResolvedVisibleMessage]:
        """Check projected messages concurrently with bounded lookups and keep their original order."""
        messages = {message.event_id: message for message in history}

        async def allows(event_id: str) -> bool:
            return await self.allows_message(messages[event_id], thread_history=history)

        allowed = await filter_event_ids(messages, allows)
        return [message for event_id, message in messages.items() if event_id in allowed]

    async def allows_message(
        self,
        message: ResolvedVisibleMessage,
        *,
        thread_history: ThreadHistoryResult | None = None,
    ) -> bool:
        """Allow the original and replacement, and the source history of any summary notice."""
        if not await self._allows_message_timestamps(message):
            return False
        if self.is_unrestricted:
            return True
        if message.original_timestamp_known:
            if message.original_is_summary or is_thread_summary_content(message.content):
                return await self._allows_summary(message.thread_id or _summary_thread(message.content), thread_history)
            if message.edited_timestamp is None or message.original_content_known:
                return True
            # A fully visible projected thread also covers any original summary notices in it.
            if message.thread_id is not None and await self._allows_summary(message.thread_id, thread_history):
                return True
        return await self._allows_message_with_original(message, thread_history)

    async def _allows_message_with_original(
        self,
        message: ResolvedVisibleMessage,
        thread_history: ThreadHistoryResult | None,
    ) -> bool:
        original = await self._read_replacement_original(message.event_id)
        if original is None or not await self.allows_timestamp(original.get("origin_server_ts")):
            return False
        original_content = original.get("content")
        if not (is_thread_summary_content(original_content) or is_thread_summary_content(message.content)):
            return True
        original_thread = (
            message.thread_id or EventInfo.from_event(original).thread_id or _summary_thread(original_content)
        )
        if not await self._allows_summary(original_thread, thread_history):
            return False
        replacement_thread = _summary_thread(message.content) if is_thread_summary_content(message.content) else None
        return (
            replacement_thread is None
            or replacement_thread == original_thread
            or await self._allows_summary(replacement_thread)
        )

    async def _allows_message_source(self, message: ResolvedVisibleMessage) -> bool:
        return await self._allows_message_timestamps(message) and (
            message.original_timestamp_known or await self.allows_event(message.event_id)
        )

    async def _allows_message_timestamps(self, message: ResolvedVisibleMessage) -> bool:
        return await self.allows_timestamp(message.timestamp) and (
            message.edited_timestamp is None or await self.allows_timestamp(message.edited_timestamp)
        )


async def read_room_history_window(
    context: ToolRuntimeContext,
    room_id: str,
    *,
    state_events: Sequence[Mapping[str, Any]] | None = None,
    state_response: nio.RoomGetStateResponse | None = None,
    for_requester: bool = False,
) -> RoomReadHistoryWindow:
    """Load history policy, optionally using only the requester's own memberships for cutoffs."""
    try:
        if state_response is not None:
            state = RoomHistoryState.from_response(state_response)
        elif state_events is not None:
            state = RoomHistoryState.from_events(state_events)
        else:
            response = await read_authorization_room_state(context.client, room_id)
            if not isinstance(response, nio.RoomGetStateResponse):
                return RoomReadHistoryWindow(context, room_id, None)
            state = RoomHistoryState.from_response(response)
    except Exception:
        logger.warning("Failed to resolve room read history window", room_id=room_id, exc_info=True)
        return RoomReadHistoryWindow(context, room_id, None)
    return RoomReadHistoryWindow(context, room_id, state, _for_requester=for_requester)


async def read_history_scoped_state_content(
    context: ToolRuntimeContext,
    room_id: str,
    event_type: str,
    state_key: str,
) -> dict[str, Any] | nio.RoomGetStateError | nio.RoomGetEventError | Exception | None:
    """Read one history-scoped state event; the content-only endpoint cannot prove its timestamp."""
    try:
        response = await read_filtered_room_state(context.client, room_id, (*AUTHORIZATION_STATE_TYPES, event_type))
    except Exception as exc:
        return exc
    if not isinstance(response, nio.RoomGetStateResponse):
        return response
    window = await read_room_history_window(context, room_id, state_response=response)
    for event in response.events:
        if (
            isinstance(event, dict)
            and event.get("type") == event_type
            and event.get("state_key") == state_key
            and isinstance(content := event.get("content"), dict)
            and await window.allows_timestamp(event.get("origin_server_ts"))
        ):
            if window.is_unrestricted:
                return content
            root = _history_scoped_thread_id(event)
            if root is not None:
                result = await read_event_timestamp_result(context.client, room_id, root)
                if isinstance(result, (nio.RoomGetEventError, Exception)):
                    return result
                return content if await window.allows_timestamp(result) else None
    return None
