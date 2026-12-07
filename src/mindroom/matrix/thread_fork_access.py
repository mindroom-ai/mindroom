"""Fail-closed authorization gate for reading cross-room thread fork prefixes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import nio

from mindroom.constants import ORIGINAL_SENDER_KEY
from mindroom.contacts.store import is_contact_room
from mindroom.matrix.client_delivery import cached_room
from mindroom.matrix.history_visibility import RoomHistoryState, filter_event_ids
from mindroom.matrix.thread_forks import (
    CrossRoomForkAuthorization,
    CrossRoomForkDecision,
    CrossRoomForkHop,
)
from mindroom.requester_identity import (
    equivalent_requester_ids,
    is_human_requester_id,
    is_persisted_managed_entity_id,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

__all__ = ["authorize_cross_room_fork_access"]

_SAFE_OUTPUT_HISTORY_VISIBILITIES = frozenset({"shared", "invited", "joined"})
# Context reads fetch historical room state, so don't issue one for every event in a very long prefix.
_MAX_EVENT_CONTEXT_READS = 100
_DENIED = CrossRoomForkAuthorization(CrossRoomForkDecision.DENIED)
_DEFERRED = CrossRoomForkAuthorization(CrossRoomForkDecision.DEFERRED)
_ALLOWED = CrossRoomForkAuthorization(CrossRoomForkDecision.ALLOWED)


def _fork_root_author(
    fork_root: ResolvedVisibleMessage,
    config: Config,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Return the authenticated human author of a cross-room fork root, or None."""
    author = fork_root.sender
    if is_persisted_managed_entity_id(author, config, runtime_paths):
        relayed = fork_root.content.get(ORIGINAL_SENDER_KEY)
        if not isinstance(relayed, str) or not relayed:
            return None
        author = relayed
    return author if is_human_requester_id(author, config, runtime_paths) else None


def _involves_contact_room(runtime_paths: RuntimePaths, hop: CrossRoomForkHop, output_room_id: str) -> bool:
    try:
        return any(
            is_contact_room(runtime_paths, room_id)
            for room_id in {hop.target_room_id, hop.child_room_id, hop.parent_room_id, output_room_id}
        )
    except (OSError, ValueError):
        return True


def _audience_joined_to_parent(
    user_ids: Iterable[str],
    parent_joined: Collection[str],
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Return whether every non-persisted-managed member in ``user_ids`` is currently joined to ``parent_joined``."""
    return all(
        any(candidate in parent_joined for candidate in equivalent_requester_ids(user_id, config, runtime_paths))
        for user_id in user_ids
        if not is_persisted_managed_entity_id(user_id, config, runtime_paths)
    )


@dataclass(frozen=True)
class _ForkRoomState:
    """Authorization inputs from one full room-state response."""

    history: RoomHistoryState
    members: frozenset[str]
    encrypted: bool


async def _read_fork_room_state(client: nio.AsyncClient, room_id: str) -> _ForkRoomState | None:
    try:
        response = await client.room_get_state(room_id)
        if (
            not isinstance(response, nio.RoomGetStateResponse)
            or response.room_id != room_id
            or not response.events
            or getattr(response, "has_invalid_encryption_state", False)
        ):
            return None
        history = RoomHistoryState.from_response(response)
    except Exception:
        return None

    members: set[str] = set()
    encrypted = False
    for event in response.events:
        if event["type"] == "m.room.member" and event["content"]["membership"] in ("join", "invite"):
            members.add(event["state_key"])
        if event["type"] == "m.room.encryption":
            state_key = event.get("state_key")
            if not isinstance(state_key, str):
                return None
            if state_key == "":
                if not isinstance(event.get("content"), dict):
                    return None
                encrypted = True
    return _ForkRoomState(history, frozenset(members), encrypted)


async def _joined_at_parent_event(client: nio.AsyncClient, room_id: str, event_id: str) -> Collection[str]:
    """Read membership at the event, not state as of a later event or the current room."""
    path = nio.Api._build_path(
        ["rooms", room_id, "context", event_id],
        {"limit": 0, "filter": json.dumps({"types": ["m.room.member"]})},
    )
    try:
        response = await client.send("GET", path, headers={"Authorization": f"Bearer {client.access_token}"})
        async with response:
            if response.status != 200:
                return ()
            snapshot = await response.json()
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("events_after", []) != []  # State is for the last event in the response.
            or not isinstance(event := snapshot.get("event"), dict)
            or event.get("event_id") != event_id
            or event.get("room_id", room_id) != room_id
            # Some homeservers fall back to current state for a backfilled event. Require evidence
            # that they know the bot's membership at the event itself (MSC4115), not just a state list.
            or not isinstance(unsigned := event.get("unsigned"), dict)
            or unsigned.get("membership") != "join"
            or not isinstance(state := snapshot.get("state"), list)
        ):
            return ()
        return RoomHistoryState.from_events(state).joined_members.keys()
    except Exception:
        return ()


async def _allow_parent_segment_for_audience(
    client: nio.AsyncClient,
    segment: Sequence[ResolvedVisibleMessage],
    *,
    parent_room_id: str,
    audience_parent_id_groups: tuple[frozenset[str], ...],
) -> CrossRoomForkDecision:
    """Require join evidence for every original and visible revision; timestamps cannot order either."""
    event_ids = {event_id for message in segment for event_id in (message.event_id, message.visible_event_id)}
    if len(event_ids) > _MAX_EVENT_CONTEXT_READS:
        return CrossRoomForkDecision.DENIED

    async def allows_event(event_id: str) -> bool:
        joined = await _joined_at_parent_event(client, parent_room_id, event_id)
        return all(any(user_id in joined for user_id in group) for group in audience_parent_id_groups)

    allowed = await filter_event_ids(event_ids, allows_event)
    return CrossRoomForkDecision.ALLOWED if allowed == event_ids else CrossRoomForkDecision.DENIED


def _required_parent_humans(
    hop: CrossRoomForkHop,
    requester_id: str | None,
    config: Config,
    runtime_paths: RuntimePaths,
) -> tuple[str, ...] | None:
    """Return the human principals that must be joined to ``hop.parent_room_id``, or None if invalid."""
    if requester_id is None or not is_human_requester_id(requester_id, config, runtime_paths):
        return None
    if hop.child_room_id == hop.parent_room_id:
        return (requester_id,)
    fork_author = _fork_root_author(hop.fork_root, config, runtime_paths)
    return None if fork_author is None else (requester_id, fork_author)


async def _collect_authorized_destination_audience(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    parent_room_id: str,
    parent_state: _ForkRoomState,
    destination_room_ids: Iterable[str],
) -> set[str] | None:
    """Validate encryption, visibility, and audience for every destination room."""
    audience: set[str] = set()
    for room_id in destination_room_ids:
        destination = await _read_fork_room_state(client, room_id)
        if (
            destination is None
            or client.user_id not in destination.history.joined_members
            or (destination.history.visibility_event is None and not destination.history.has_initial_visibility)
            or destination.history.visibility not in _SAFE_OUTPUT_HISTORY_VISIBILITIES
        ):
            return None
        if not _audience_joined_to_parent(
            destination.members,
            parent_state.history.joined_members,
            config,
            runtime_paths,
        ):
            return None
        parent_room = cached_room(client, parent_room_id)
        if parent_state.encrypted or (parent_room is not None and parent_room.encrypted):
            # Delivery still trusts the nio cache when populated; a stale clear entry is unsafe.
            dest_room = cached_room(client, room_id)
            if not destination.encrypted or (dest_room is not None and not dest_room.encrypted):
                return None
        audience.update(
            user_id
            for user_id in destination.members
            if not is_persisted_managed_entity_id(user_id, config, runtime_paths)
        )
    return audience


def _authorize_parent_history_visibility(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    parent_room_id: str,
    parent_state: RoomHistoryState,
    audience_members: set[str],
) -> CrossRoomForkAuthorization:
    """Verify parent room history visibility, checking membership at each event when needed."""
    if parent_state.has_initial_visibility:
        return _ALLOWED

    audience_parent_id_groups = tuple(
        dict.fromkeys(
            frozenset(parent_state.joined_members.keys() & equivalent_requester_ids(user_id, config, runtime_paths))
            for user_id in audience_members
        ),
    )
    return CrossRoomForkAuthorization(
        CrossRoomForkDecision.ALLOWED,
        allow_segment=partial(
            _allow_parent_segment_for_audience,
            client,
            parent_room_id=parent_room_id,
            audience_parent_id_groups=audience_parent_id_groups,
        ),
    )


async def authorize_cross_room_fork_access(
    *,
    client: nio.AsyncClient | None,
    config: Config,
    runtime_paths: RuntimePaths,
    hop: CrossRoomForkHop,
    requester_id: str | None,
    nonblocking: bool,
    target_room: nio.MatrixRoom | None = None,
    output_room_id: str | None = None,
    output_room: nio.MatrixRoom | None = None,
) -> CrossRoomForkAuthorization:
    """Authorize one cross-room parent segment and return any required post-cut visibility check.

    The provided room objects are accepted for caller compatibility. Authorization reads server state,
    and only nio's own cache can indicate how the sender would deliver a reply.
    """
    del target_room, output_room
    if nonblocking:
        return _DEFERRED
    effective_output_room_id = hop.target_room_id if output_room_id is None else output_room_id
    required_humans = _required_parent_humans(hop, requester_id, config, runtime_paths)
    if (
        client is None
        or not client.user_id
        or requester_id is None
        or required_humans is None
        or _involves_contact_room(runtime_paths, hop, effective_output_room_id)
    ):
        return _DENIED

    parent_state = await _read_fork_room_state(client, hop.parent_room_id)
    if parent_state is None:
        return _DENIED
    parent_joined = parent_state.history.joined_members
    if client.user_id not in parent_joined or not _audience_joined_to_parent(
        required_humans,
        parent_joined,
        config,
        runtime_paths,
    ):
        return _DENIED

    destination_audience = await _collect_authorized_destination_audience(
        client,
        config,
        runtime_paths,
        parent_room_id=hop.parent_room_id,
        parent_state=parent_state,
        destination_room_ids=dict.fromkeys(
            room_id for room_id in (hop.target_room_id, effective_output_room_id) if room_id != hop.parent_room_id
        ),
    )
    if destination_audience is None:
        return _DENIED

    return _authorize_parent_history_visibility(
        client,
        config,
        runtime_paths,
        parent_room_id=hop.parent_room_id,
        parent_state=parent_state.history,
        audience_members=set(required_humans) | destination_audience,
    )
