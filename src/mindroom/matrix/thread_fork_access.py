"""Fail-closed authorization gate for reading cross-room thread fork prefixes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from itertools import batched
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
_EVENT_CONTEXT_BATCH_SIZE = 32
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


async def _read_json_object(client: nio.AsyncClient, path: str) -> dict[str, object]:
    try:
        response = await client.send("GET", path, headers={"Authorization": f"Bearer {client.access_token}"})
        async with response:
            if response.status != 200:
                return {}
            payload = await response.json()
            return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


async def _uses_tuwunel_member_tokens(client: nio.AsyncClient) -> bool:
    """Only interpret opaque pagination tokens for the known Tuwunel dialect."""
    versions = await _read_json_object(client, "/_matrix/client/versions")
    server = versions.get("net.zemos.msc4383.server")
    return (
        isinstance(server, dict)
        and server.get("name") == "Tuwunel"
        and isinstance(version := server.get("version"), str)
        and version.startswith("2.1.")
    )


async def _tuwunel_members_at_anchor(
    client: nio.AsyncClient,
    room_id: str,
    context: dict[str, object],
) -> object:
    # Tuwunel 2.1's zero-limit context starts at the anchor's count. /members?at reads the state
    # recorded before the next event after `at`, so request exactly one count before the anchor.
    # Unlike /context, this returns an error if that event has no recorded state.
    start = context.get("start")
    if not isinstance(start, str) or not start.isascii() or not start.isdecimal() or len(start) > 19:
        return None
    count = int(start)
    if not 1 < count < 2**63 - 1 or context.get("end") != str(count + 1):
        return None
    path = nio.Api._build_path(["rooms", room_id, "members"], {"at": count - 1, "membership": "join"})
    return (await _read_json_object(client, path)).get("chunk")


async def _joined_at_parent_event(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    *,
    tuwunel_member_tokens: bool,
) -> Collection[str]:
    """Read membership at the event, not state as of a later event or the current room."""
    state_filter = {"lazy_load_members": True} if tuwunel_member_tokens else {"types": ["m.room.member"]}
    path = nio.Api._build_path(
        ["rooms", room_id, "context", event_id],
        {"limit": 0, "filter": json.dumps(state_filter)},
    )
    snapshot = await _read_json_object(client, path)
    event = snapshot.get("event")
    if (
        snapshot.get("events_after", []) != []  # State is for the last event in the response.
        or not isinstance(event, dict)
        or event.get("event_id") != event_id
        or event.get("room_id", room_id) != room_id
    ):
        return ()
    if tuwunel_member_tokens:
        # Clear rooms do not get MSC4115 membership, and context state can be current state.
        if snapshot.get("events_before", []) != []:
            return ()
        state = await _tuwunel_members_at_anchor(client, room_id, snapshot)
    elif isinstance(unsigned := event.get("unsigned"), dict) and unsigned.get("membership") == "join":
        state = snapshot.get("state")
    else:
        return ()
    if not isinstance(state, list):
        return ()
    try:
        joined = RoomHistoryState.from_events(state).joined_members.keys()
    except ValueError:
        return ()
    # A departed reader can receive membership as of their departure instead of the requested position.
    return joined if not tuwunel_member_tokens or client.user_id in joined else ()


async def _allow_parent_segment_for_audience(
    client: nio.AsyncClient,
    segment: Sequence[ResolvedVisibleMessage],
    *,
    parent_room_id: str,
    audience_parent_id_groups: tuple[frozenset[str], ...],
) -> CrossRoomForkDecision:
    """Require join evidence for every original and visible revision; timestamps cannot order either."""
    if not segment:
        return CrossRoomForkDecision.ALLOWED
    event_ids = dict.fromkeys(
        event_id for message in segment for event_id in (message.event_id, message.visible_event_id)
    )
    tuwunel_member_tokens = await _uses_tuwunel_member_tokens(client)

    async def allows_event(event_id: str) -> bool:
        joined = await _joined_at_parent_event(
            client,
            parent_room_id,
            event_id,
            tuwunel_member_tokens=tuwunel_member_tokens,
        )
        return all(any(user_id in joined for user_id in group) for group in audience_parent_id_groups)

    # Stop dispatching new reads once any event fails; filter_event_ids bounds concurrency within a batch.
    for batch in batched(event_ids, _EVENT_CONTEXT_BATCH_SIZE, strict=False):
        if len(await filter_event_ids(batch, allows_event)) != len(batch):
            return CrossRoomForkDecision.DENIED
    return CrossRoomForkDecision.ALLOWED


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
