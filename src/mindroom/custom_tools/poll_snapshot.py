"""Read a poll and its Matrix relations within the requester's history window."""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import nio

from mindroom.custom_tools.poll_write import MATRIX_READ_ERRORS, PollToolError, read_poll_power
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.matrix.client_visible_messages import RawRoomEventResponse, room_timeline_event_source
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import POLL_EVENT_TYPES, POLL_RESPONSE_EVENT_TYPES
from mindroom.matrix.polls import (
    PollRelationEvent,
    derive_poll_state,
    is_poll_end_for,
    parse_poll_start_content,
    poll_relation_type,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.custom_tools.poll_write import PollPower
    from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow
    from mindroom.matrix.polls import PollState
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["LoadedPoll", "load_poll"]

_MAX_RELATION_EVENTS = 5000
# nio paginates internally; bound wall time as well as events, including empty pages with continuations.
_RELATION_TIMEOUT_SECONDS = 30


@dataclass(slots=True)
class _PollRelations:
    edits: list[PollRelationEvent] = field(default_factory=list)
    responses: list[PollRelationEvent] = field(default_factory=list)
    ends: list[PollRelationEvent] = field(default_factory=list)
    unreadable_count: int = 0
    unreadable_edit: bool = False
    unreadable_reference_senders: set[str] = field(default_factory=set)
    history_complete: bool = True

    async def _add_unreadable(
        self,
        event: nio.Event,
        raw: Mapping[str, object],
        root: PollRelationEvent,
        window: RoomReadHistoryWindow,
    ) -> None:
        wire_content = raw.get("content")
        relation = poll_relation_type(wire_content, root.event_id) if isinstance(wire_content, dict) else None
        if relation in ("m.reference", "m.replace"):
            if not await window.allows_timestamp(event.server_timestamp):
                self.history_complete = False
                return
            self.unreadable_count += 1
            if relation == "m.reference":
                self.unreadable_reference_senders.add(event.sender)
            else:
                self.unreadable_edit |= event.sender == root.sender
        elif relation is None:
            # A direct relation without a usable cleartext binding cannot prove what it was.
            self.history_complete = False

    async def add(
        self,
        event: nio.Event,
        client: nio.AsyncClient,
        room_id: str,
        root: PollRelationEvent,
        window: RoomReadHistoryWindow,
    ) -> None:
        if (raw := room_timeline_event_source(event, room_id)) is None:
            return
        if isinstance(event, nio.MegolmEvent) and not event.room_id:
            event.room_id = room_id
        clear = readable_event(client, event)
        if clear is None:
            await self._add_unreadable(event, raw, root, window)
            return
        source = room_timeline_event_source(clear, room_id)
        if source is None or source.get("type") not in POLL_EVENT_TYPES:
            return
        parsed = PollRelationEvent.from_source(source)
        if parsed is None:
            return
        relation = poll_relation_type(parsed.content, root.event_id)
        is_edit = relation == "m.replace" and parsed.event_type == root.event_type and parsed.sender == root.sender
        is_end = is_poll_end_for(parsed, root.event_id)
        is_response = relation == "m.reference" and parsed.event_type in POLL_RESPONSE_EVENT_TYPES
        if not (is_edit or is_end or is_response):
            return
        # The root already passed the window; direct relations depend only on that root and their own timestamp.
        if not await window.allows_timestamp(parsed.origin_server_ts):
            self.history_complete = False
        elif is_edit:
            self.edits.append(parsed)
        elif is_end:
            self.ends.append(parsed)
        else:
            self.responses.append(parsed)


async def _read_relations(
    client: nio.AsyncClient,
    room_id: str,
    root: PollRelationEvent,
    window: RoomReadHistoryWindow,
) -> _PollRelations:
    result = _PollRelations()
    seen: set[str] = set()
    try:
        async with (
            asyncio.timeout(_RELATION_TIMEOUT_SECONDS),
            aclosing(client.room_get_event_relations(room_id, root.event_id, recurse=False, limit=100)) as relations,
        ):
            fetched = 0
            async for event in relations:
                if fetched == _MAX_RELATION_EVENTS:
                    result.history_complete = False
                    break
                fetched += 1
                if not isinstance(event, nio.Event):
                    result.history_complete = False
                    continue
                if event.event_id not in seen:
                    seen.add(event.event_id)
                    await result.add(event, client, room_id, root, window)
    except MATRIX_READ_ERRORS:
        result.history_complete = False
    return result


@dataclass(frozen=True, slots=True)
class LoadedPoll:
    """A poll snapshot and the authority and evidence available for writes."""

    root: PollRelationEvent
    state: PollState
    power: PollPower | None
    closure_complete: bool


async def load_poll(
    context: ToolRuntimeContext,
    room_id: str,
    event_id: str,
    *,
    action: str,
) -> LoadedPoll:
    """Load a readable poll, its tally, and state needed for the requested action."""
    client = context.client
    try:
        method, path = nio.Api.room_get_event(client.access_token, room_id, event_id)
        response = await client._send(RawRoomEventResponse, method, path, response_data=(room_id,))
        clear = (
            readable_event(client, response.event)
            if isinstance(response, RawRoomEventResponse)
            and room_timeline_event_source(response.event, room_id) is not None
            else None
        )
    except MATRIX_READ_ERRORS:
        clear = None
    if (
        clear is None
        or (source := room_timeline_event_source(clear, room_id)) is None
        or (root := PollRelationEvent.from_source(source)) is None
        or root.event_id != event_id
        or EventInfo.from_event(source).is_edit
        or parse_poll_start_content(root.content, root.event_type) is None
    ):
        msg = "No readable poll start at event_id."
        raise PollToolError(msg)
    window = await read_room_history_window(context, room_id, for_requester=context.requester_id is not None)
    if not await window.allows_raw_event(source):
        msg = "Poll is outside the requester's readable room history."
        raise PollToolError(msg)
    relations = await _read_relations(client, room_id, root, window)
    needs_redaction = action == "close" or any(end.sender != root.sender for end in relations.ends)
    power = await read_poll_power(client, room_id) if action != "get" or needs_redaction else None
    redaction_readable = power is not None and power.redact_level is not None
    history_complete = relations.history_complete and (not needs_redaction or redaction_readable)

    def may_close(sender: str) -> bool:
        return sender == root.sender or (power is not None and power.allows_redaction(sender))

    # Missing ballot plaintext makes the tally unknown, but only a sender with close authority
    # could have posted an end instead of voting. If we lack their power levels we cannot rule that out.
    possible_hidden_end = any(
        not redaction_readable or may_close(sender) for sender in relations.unreadable_reference_senders
    )
    return LoadedPoll(
        root,
        derive_poll_state(
            root,
            relations.edits,
            relations.responses,
            relations.ends,
            may_close=may_close,
            unreadable_count=relations.unreadable_count,
            unreadable_edit=relations.unreadable_edit,
            complete=history_complete and not (relations.unreadable_reference_senders or relations.unreadable_edit),
        ),
        power,
        closure_complete=history_complete and not possible_hidden_end,
    )
