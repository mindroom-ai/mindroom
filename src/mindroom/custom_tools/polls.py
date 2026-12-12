"""Room-context tool for native Matrix polls."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import aclosing
from dataclasses import asdict, dataclass, field
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING, ClassVar, Literal

import nio
from aiohttp import ClientError

from mindroom.constants import ACTING_REQUESTER_KEY
from mindroom.custom_tools.attachment_helpers import (
    explicit_thread_root,
    resolve_context_thread_id,
    resolve_requested_room_id,
    room_access_allowed,
)
from mindroom.custom_tools.matrix_helpers import check_rate_limit
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.delegation.lifecycle import running_child_run
from mindroom.matrix.client_delivery import (
    cached_room,
    resolve_room_encryption_outcome,
    send_room_event_result,
)
from mindroom.matrix.client_visible_messages import RawRoomEventResponse, room_timeline_event_source
from mindroom.matrix.conversation_hydration import readable_event
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import (
    POLL_EVENT_TYPES,
    STABLE_POLL_END_TYPE,
    STABLE_POLL_START_TYPE,
    UNSTABLE_POLL_END_TYPE,
    UNSTABLE_POLL_START_TYPE,
    is_poll_end_type,
    is_poll_response_type,
)
from mindroom.matrix.joined_members import read_joined_members
from mindroom.matrix.large_messages import fits_one_event
from mindroom.matrix.message_builder import build_thread_relation
from mindroom.matrix.polls import (
    PollAnswer,
    PollKind,
    PollRelationEvent,
    PollStart,
    build_poll_edit_content,
    build_poll_end_content,
    build_poll_start_content,
    derive_poll_state,
    is_poll_end_for,
    new_answer_id,
    parse_poll_start_content,
    poll_relation_type,
    validate_poll_draft,
)
from mindroom.matrix.provenance import TurnOutput, stamped
from mindroom.matrix.room_power import send_power_level, user_power_level
from mindroom.matrix.room_reconciliation import read_room_creators
from mindroom.matrix_identifiers import storable_matrix_id
from mindroom.requester_identity import equivalent_requester_ids, is_persisted_managed_entity_id
from mindroom.tool_system.authoring import Toolkit, tool

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.custom_tools.room_read_history import RoomReadHistoryWindow
    from mindroom.matrix.polls import PollState
    from mindroom.tool_system.runtime_context import ToolRuntimeContext

__all__ = ["PollsTools"]

_MAX_RELATION_EVENTS = 5000
# nio paginates internally; bound wall time as well as events, including empty pages with continuations.
_RELATION_TIMEOUT_SECONDS = 30
_MATRIX_READ_ERRORS = (ClientError, nio.ProtocolError, TimeoutError, ValueError)
_REDACTION = "m.room.redaction"
_payload = partial(custom_tool_payload, "polls")


class _PollToolError(Exception):
    """A poll action that cannot be completed safely."""


@dataclass(frozen=True, slots=True)
class _PollPower:
    levels: Mapping[str, object]
    creators: frozenset[str]
    redact_level: int | None

    def level(self, sender: str) -> float:
        return user_power_level(self.levels, sender, self.creators)

    def allows_redaction(self, sender: str) -> bool:
        return self.redact_level is not None and self.level(sender) >= self.redact_level


async def _read_poll_power(client: nio.AsyncClient, room_id: str) -> _PollPower | None:
    try:
        response = await client.room_get_state_event(room_id, "m.room.power_levels")
        if not isinstance(response, nio.RoomGetStateEventResponse) or not isinstance(response.content, dict):
            return None
        levels = response.content
        send = send_power_level(levels, _REDACTION)
        # A missing redact threshold defaults to 50, not events_default. Parse it with the same Matrix level rules.
        redact = send_power_level({"events_default": levels.get("redact", 50)}, _REDACTION)
        redact_level = max(send, redact) if send is not None and redact is not None else None
        creators = await read_room_creators(client, room_id)
        return None if creators is None else _PollPower(levels, creators, redact_level)
    except _MATRIX_READ_ERRORS:
        return None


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
        is_response = relation == "m.reference" and is_poll_response_type(parsed.event_type)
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
    except _MATRIX_READ_ERRORS:
        result.history_complete = False
    return result


@dataclass(frozen=True, slots=True)
class _LoadedPoll:
    root: PollRelationEvent
    state: PollState
    power: _PollPower | None
    closure_complete: bool


async def _load_poll(
    context: ToolRuntimeContext,
    room_id: str,
    event_id: str,
    *,
    action: str,
) -> _LoadedPoll | str:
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
    except _MATRIX_READ_ERRORS:
        clear = None
    if (
        clear is None
        or (source := room_timeline_event_source(clear, room_id)) is None
        or (root := PollRelationEvent.from_source(source)) is None
        or root.event_id != event_id
        or EventInfo.from_event(source).is_edit
        or parse_poll_start_content(root.content, root.event_type) is None
    ):
        return "No readable poll start at event_id."
    window = await read_room_history_window(context, room_id)
    if not await window.allows_raw_event(source):
        return "Poll is outside the requester's readable room history."
    relations = await _read_relations(client, room_id, root, window)
    needs_redaction = action == "close" or any(end.sender != root.sender for end in relations.ends)
    power = await _read_poll_power(client, room_id) if action != "get" or needs_redaction else None
    redaction_readable = power is not None and power.redact_level is not None
    history_complete = relations.history_complete and (not needs_redaction or redaction_readable)

    def may_close(sender: str) -> bool:
        return sender == root.sender or (power is not None and power.allows_redaction(sender))

    # Missing ballot plaintext makes the tally unknown, but only a sender with close authority
    # could have posted an end instead of voting. If we lack their power levels we cannot rule that out.
    possible_hidden_end = any(
        not redaction_readable or may_close(sender) for sender in relations.unreadable_reference_senders
    )
    return _LoadedPoll(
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


def _poll_draft(
    question: str | None,
    answers: list[str | dict[str, str]] | None,
    kind: str | None,
    max_selections: int | None,
    *,
    original: PollStart | None = None,
) -> PollStart:
    old_ids = {answer.text.casefold(): answer.id for answer in original.answers} if original else {}
    explicit_ids = {answer.get("id") for answer in answers or () if isinstance(answer, dict)} if original else set()
    options: list[PollAnswer] = []
    for answer in answers or ():
        text = answer if isinstance(answer, str) else answer.get("text", "")
        answer_id = answer.get("id") if original and isinstance(answer, dict) else None
        if answer_id is None:
            previous = old_ids.get(text.strip().casefold())
            answer_id = previous if previous is not None and previous not in explicit_ids else new_answer_id()
        options.append(PollAnswer(answer_id, text))
    default_kind = original.kind if original else PollKind.DISCLOSED
    default_limit = original.max_selections if original else 1
    draft = PollStart(
        question or "",
        tuple(options),
        PollKind(kind) if kind is not None else default_kind,
        max_selections if max_selections is not None else default_limit,
        original.event_type if original else UNSTABLE_POLL_START_TYPE,
    )
    validate_poll_draft(draft)
    return draft


def _get_fields(poll: _LoadedPoll) -> dict[str, object]:
    state = poll.state
    result: dict[str, object] = {
        "event_id": poll.root.event_id,
        "question": state.start.question,
        "answers": [asdict(answer) for answer in state.start.answers],
        "kind": state.start.kind,
        "max_selections": state.start.max_selections,
        "ended": state.ended,
        "end_event_id": state.end_event_id,
        "total_voters": state.total_voters,
        "has_responses": state.has_responses,
        "complete": state.complete,
        "unreadable_count": state.unreadable_count,
    }
    # Do not present a stale tally or a winner if any known part of the poll is missing.
    if state.show_results and state.complete:
        result.update(counts=dict(state.counts), winner_ids=state.winner_ids)
    else:
        result["results_hidden"] = True
    return result


async def _joined_requester_ids(context: ToolRuntimeContext, room_id: str) -> set[str]:
    requester = context.requester_id
    if not requester:
        return set()
    try:
        response = await read_joined_members(context.client, room_id)
    except _MATRIX_READ_ERRORS:
        response = None
    if not isinstance(response, nio.JoinedMembersResponse) or response.room_id != room_id:
        msg = "Cannot verify requester membership in the target room."
        raise _PollToolError(msg)
    joined = {member.user_id for member in response.members}
    if not (requesters := joined & equivalent_requester_ids(requester, context.current_config, context.runtime_paths)):
        msg = "Requester needs current room membership to write polls."
        raise _PollToolError(msg)
    return requesters


def _require_send_power(
    sender: str,
    requesters: set[str],
    power: _PollPower | None,
    event_type: str,
) -> None:
    if power is None or (required := send_power_level(power.levels, event_type)) is None:
        msg = "Cannot safely send a poll: required room power levels are unavailable."
        raise _PollToolError(msg)
    if requesters and not any(power.level(requester) >= required for requester in requesters):
        msg = f"Requester lacks permission to send {event_type} in this room."
        raise _PollToolError(msg)
    if power.level(sender) < required:
        msg = f"The sending account lacks permission to send {event_type} in this room."
        raise _PollToolError(msg)


async def _send_poll_event(
    context: ToolRuntimeContext,
    room_id: str,
    event_type: str,
    content: dict[str, object],
    *,
    power: _PollPower | None,
    root: PollRelationEvent | None = None,
) -> str:
    client = context.client
    requesters = await _joined_requester_ids(context, room_id)
    if root is not None:
        requesters = _management_requesters(context, requesters, root, power, closing=is_poll_end_type(event_type))
    _require_send_power(client.user_id, requesters, power, event_type)
    acting_requester = (context.requester_id or None) if root is None else None
    provenance = TurnOutput(context.turn_restrictions, acting_requester=acting_requester)
    try:
        encrypted = await resolve_room_encryption_outcome(client, room_id, operation="polls", verify_plaintext=True)
    except _MATRIX_READ_ERRORS:
        encrypted = None
    # nio sends via its cached room, not the fetched encryption state. Never send against a stale plaintext cache.
    room = cached_room(client, room_id)
    if not isinstance(encrypted, bool) or (encrypted and (room is None or not room.encrypted)):
        msg = "Cannot safely send a poll: room encryption is unavailable or unverified."
        raise ValueError(msg)
    if encrypted:
        # Both event thresholds use the same power levels: the strongest eligible ID must clear both.
        _require_send_power(client.user_id, requesters, power, "m.room.encrypted")
    if not fits_one_event(
        client,
        room_id,
        stamped(content, provenance, event_type=event_type),
        room_encrypted=encrypted,
        message_type=event_type,
    ):
        msg = "Poll payload exceeds the size of one Matrix event."
        raise ValueError(msg)
    result = await send_room_event_result(
        client,
        room_id,
        event_type,
        content,
        provenance=provenance,
        operation="polls",
    )
    if not isinstance(result, nio.RoomSendResponse):
        msg = "Matrix did not accept the poll event."
        raise _PollToolError(msg)
    return result.event_id


async def _create_poll(
    context: ToolRuntimeContext,
    room_id: str,
    thread_id: str | None,
    draft: PollStart,
) -> dict[str, object]:
    explicit = thread_id not in (None, "room")
    thread_id = resolve_context_thread_id(context, room_id=room_id, thread_id=thread_id, room_timeline_sentinel="room")
    window = None
    if thread_id is not None:
        window = await read_room_history_window(context, room_id, for_requester=bool(context.requester_id))
        if explicit:
            thread_id = await explicit_thread_root(
                context,
                room_id=room_id,
                thread_id=thread_id,
                read_event_info=window.readable_event_info,
            )
    if (
        room_id == context.room_id
        and thread_id == context.resolved_thread_id
        and (running_child_run() is not None or context.is_delegated_child)
    ):
        msg = "Subagents cannot create polls in the inherited conversation. Ask the parent to post the poll."
        raise ValueError(msg)
    relation = None
    if thread_id is not None and window is not None:
        if explicit:
            # Normalization can fall back to the input when an ancestor cannot be read. Do not send to a reply.
            root = await window.readable_event_info(thread_id)
            root_allowed = root is not None and root.can_be_thread_root
        else:
            root_allowed = await window.allows_event(thread_id)  # The inherited root is already canonical.
        if not root_allowed:
            msg = "Thread root is unavailable in the requester's readable room history."
            raise _PollToolError(msg)
        latest = await context.conversation_reader.latest_thread_event_id(room_id=room_id, thread_id=thread_id)
        if latest is None or (
            latest != thread_id and not window.is_unrestricted and await window.readable_event_info(latest) is None
        ):
            latest = thread_id
        relation = build_thread_relation(thread_id, latest_thread_event_id=latest)
    content = build_poll_start_content(draft, thread_relation=relation)
    event_id = await _send_poll_event(
        context,
        room_id,
        draft.event_type,
        content,
        power=await _read_poll_power(context.client, room_id),
    )
    return {"event_id": event_id, "thread_id": thread_id, "answers": [asdict(answer) for answer in draft.answers]}


def _is_acting_requester(context: ToolRuntimeContext, root: PollRelationEvent, requester: str) -> bool:
    return root.content.get(ACTING_REQUESTER_KEY) == requester and (
        root.sender == context.client.user_id
        or is_persisted_managed_entity_id(root.sender, context.current_config, context.runtime_paths)
    )


def _management_requesters(
    context: ToolRuntimeContext,
    requesters: set[str],
    root: PollRelationEvent,
    power: _PollPower | None,
    *,
    closing: bool,
) -> set[str]:
    if not requesters or _is_acting_requester(context, root, context.requester_id):
        return requesters
    owners = {context.client.user_id}
    if closing:
        owners.add(root.sender)
    # Filter first so the ID whose power authorizes the send can also manage this poll.
    allowed = {uid for uid in requesters if uid in owners or (power is not None and power.allows_redaction(uid))}
    if not allowed:
        action = "close" if closing else "edit"
        msg = f"Requester is not authorized to {action} this poll."
        raise _PollToolError(msg)
    return allowed


def _require_edit_allowed(context: ToolRuntimeContext, poll: _LoadedPoll) -> None:
    state = poll.state
    if (
        poll.root.sender != context.client.user_id
        or state.ended
        or state.has_responses
        or state.unreadable_count
        or state.unreadable_edit
        or not state.complete
    ):
        msg = "Only the poll sender can edit a fully readable, open poll with no responses."
        raise ValueError(msg)


def _require_close_allowed(context: ToolRuntimeContext, poll: _LoadedPoll) -> None:
    state, power = poll.state, poll.power
    if not poll.closure_complete or power is None:
        msg = "Cannot close without complete poll history and readable room power levels."
        raise ValueError(msg)
    if state.ended:
        msg = "Poll is already closed."
        raise ValueError(msg)
    client_id = context.client.user_id
    if client_id != poll.root.sender and not power.allows_redaction(client_id):
        msg = "The sending account is not authorized to close this poll."
        raise ValueError(msg)


class PollsTools(Toolkit):
    """Read and manage native Matrix polls in room context."""

    _rate_lock = Lock()
    _recent_actions: ClassVar[dict[tuple[str, str, str], deque[float]]] = defaultdict(deque)

    def __init__(self) -> None:
        super().__init__(name="polls")

    @tool(offer_background_after=False, offer_output_path=False)
    async def polls(
        self,
        action: Literal["create", "get", "edit", "close"],
        room_id: str | None = None,
        thread_id: str | None = None,
        event_id: str | None = None,
        question: str | None = None,
        answers: list[str | dict[str, str]] | None = None,
        kind: Literal["disclosed", "undisclosed"] | None = None,
        max_selections: int | None = None,
    ) -> str:
        """Create, read, replace, or close a native Matrix poll. Undisclosed counts stay hidden until close.

        Args:
            action: Poll operation.
            room_id: Target room; defaults to the current room.
            thread_id: For create only; defaults to the current thread. Use "room" for the timeline.
            event_id: Poll start event ID, required for get, edit, and close.
            question: Full question for create or edit.
            answers: 2-10 options for create or edit. Use strings, or {id, text} objects to retain IDs on edit.
            kind: Whether votes are visible before close. Defaults to disclosed on create; unchanged on edit if omitted.
            max_selections: Maximum choices per voter. Defaults to 1 on create; unchanged on edit if omitted.

        """
        context = tool_context_or_error(_payload, "Matrix polls")
        if isinstance(context, str):
            return context
        resolved_room, error = await resolve_requested_room_id(context, room_id)
        if resolved_room is None or error is not None:
            return _payload("error", message=error or "A Matrix room is required.")
        if not await room_access_allowed(context, resolved_room, contact_room_ok=False):
            return _payload("error", message="Not authorized to access the target room.")
        if action != "get":
            limit_error = check_rate_limit(
                lock=self._rate_lock,
                recent_actions=self._recent_actions,
                window_seconds=30,
                max_actions=6,
                tool_name="polls",
                context=context,
                room_id=resolved_room,
            )
            if limit_error is not None:
                return _payload("error", action=action, room_id=resolved_room, message=limit_error)
        try:
            fields = await self._dispatch(
                context,
                resolved_room,
                action,
                thread_id,
                event_id,
                question,
                answers,
                kind,
                max_selections,
            )
        except (ValueError, _PollToolError) as exc:
            return _payload("error", action=action, room_id=resolved_room, message=str(exc))
        return _payload("ok", action=action, room_id=resolved_room, **fields)

    @staticmethod
    async def _dispatch(
        context: ToolRuntimeContext,
        room_id: str,
        action: str,
        thread_id: str | None,
        event_id: str | None,
        question: str | None,
        answers: list[str | dict[str, str]] | None,
        kind: str | None,
        max_selections: int | None,
    ) -> dict[str, object]:
        if action == "create":
            if event_id is not None:
                msg = "event_id is not accepted for create."
                raise ValueError(msg)
            return await _create_poll(context, room_id, thread_id, _poll_draft(question, answers, kind, max_selections))
        if action not in {"get", "edit", "close"}:
            msg = "Unsupported poll action."
            raise ValueError(msg)
        if thread_id is not None or (
            action != "edit" and any(value is not None for value in (question, answers, kind, max_selections))
        ):
            msg = "Unexpected fields for this poll action."
            raise ValueError(msg)
        if (
            event_id is None
            or not event_id.startswith("$")
            or storable_matrix_id(event_id) is None
            or len(event_id) < 2
        ):
            msg = "event_id must be a Matrix poll start event ID."
            raise _PollToolError(msg)
        poll = await _load_poll(context, room_id, event_id, action=action)
        if isinstance(poll, str):
            raise _PollToolError(poll)
        if action == "get":
            return _get_fields(poll)
        if action == "edit":
            _require_edit_allowed(context, poll)
            draft = _poll_draft(question, answers, kind, max_selections, original=poll.state.start)
            event_type = draft.event_type
            content = build_poll_edit_content(event_id, draft)
        else:
            _require_close_allowed(context, poll)
            event_type = (
                STABLE_POLL_END_TYPE if poll.root.event_type == STABLE_POLL_START_TYPE else UNSTABLE_POLL_END_TYPE
            )
            content = build_poll_end_content(event_id, event_type=event_type)
        sent = await _send_poll_event(context, room_id, event_type, content, power=poll.power, root=poll.root)
        return {"event_id": sent, "poll_event_id": event_id}
