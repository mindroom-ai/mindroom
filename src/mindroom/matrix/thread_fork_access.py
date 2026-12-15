"""Fail-closed authorization gate for reading cross-room thread fork prefixes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import nio

from mindroom.constants import ORIGINAL_SENDER_KEY
from mindroom.contacts.store import is_contact_room
from mindroom.matrix.client_delivery import cached_room
from mindroom.matrix.history_visibility import (
    RoomHistoryState,
    is_valid_history_timestamp,
    read_authorization_room_state,
)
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
    from collections.abc import Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage

__all__ = ["RoomAudience", "authorize_cross_room_fork_access", "read_room_audience", "room_audience_has_history"]

_SAFE_OUTPUT_HISTORY_VISIBILITIES = frozenset({"shared", "invited", "joined"})
_DENIED = CrossRoomForkAuthorization(CrossRoomForkDecision.DENIED)
_DEFERRED = CrossRoomForkAuthorization(CrossRoomForkDecision.DEFERRED)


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


@dataclass(frozen=True)
class RoomAudience:
    """Authorization inputs from one room-state response."""

    history: RoomHistoryState
    members: frozenset[str]
    encrypted: bool


async def read_room_audience(client: nio.AsyncClient, room_id: str) -> RoomAudience | None:
    """Load the current joined/invited audience and authoritative encryption state."""
    try:
        response = await read_authorization_room_state(client, room_id)
        if (
            not isinstance(response, nio.RoomGetStateResponse)
            or response.room_id != room_id
            or not response.events
            or getattr(response, "has_invalid_encryption_state", False)
        ):
            return None
        history = RoomHistoryState.from_response(response)
        # A complete snapshot must include m.room.create before absence of encryption can be trusted.
        if history.create_event is None:
            return None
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
                content = event.get("content")
                if not isinstance(content, dict) or content.get("algorithm") != "m.megolm.v1.aes-sha2":
                    return None
                encrypted = True
    return RoomAudience(history, frozenset(members), encrypted)


async def _allow_timestamps_for_audience(
    client: nio.AsyncClient,
    earliest_timestamp: int,
    *,
    parent_room_id: str,
    parent_state: RoomHistoryState,
    audience_parent_id_groups: set[frozenset[str]],
) -> CrossRoomForkDecision:
    """Require the current broad policy or every audience member's join to predate the segment."""
    visibility_ts = (
        parent_state.visibility_event.get("origin_server_ts") if parent_state.visibility_event is not None else None
    )
    if (
        parent_state.visibility in ("shared", "world_readable")
        and is_valid_history_timestamp(visibility_ts)
        and visibility_ts < earliest_timestamp
    ):
        return CrossRoomForkDecision.ALLOWED

    return (
        CrossRoomForkDecision.ALLOWED
        if await _all_joined_before(client, earliest_timestamp, parent_room_id, parent_state, audience_parent_id_groups)
        else CrossRoomForkDecision.DENIED
    )


async def _all_joined_before(
    client: nio.AsyncClient,
    timestamp: int,
    room_id: str,
    history: RoomHistoryState,
    audience: set[frozenset[str]],
) -> bool:
    # Config disallows shared aliases and alias chains, so distinct groups never repeat a membership walk.
    for accounts in audience:
        for member_id in sorted(accounts):
            try:
                member_history = await history.history_for(client, room_id, member_id)
            except Exception:  # noqa: S112 - Another equivalent ID can still prove the join.
                continue
            since = member_history.since("joined") if member_history is not None else None
            # A same-millisecond join does not prove it came before the original or edit.
            if since is not None and since < timestamp:
                break
        else:
            return False
    return True


async def _allow_parent_segment_for_audience(
    client: nio.AsyncClient,
    segment: Sequence[ResolvedVisibleMessage],
    *,
    parent_room_id: str,
    parent_state: RoomHistoryState,
    audience_parent_id_groups: set[frozenset[str]],
) -> CrossRoomForkDecision:
    """Apply the audience proof to the oldest original or edit in the prefix."""
    if not segment:
        return CrossRoomForkDecision.ALLOWED
    timestamps: list[int] = []
    for message in segment:
        edited_timestamp = message.edited_timestamp
        if (
            not message.original_timestamp_known
            or not is_valid_history_timestamp(message.timestamp)
            or (edited_timestamp is not None and not is_valid_history_timestamp(edited_timestamp))
        ):
            return CrossRoomForkDecision.DENIED
        timestamps.append(message.timestamp)
        if edited_timestamp is not None:
            timestamps.append(edited_timestamp)
    return await _allow_timestamps_for_audience(
        client,
        min(timestamps),
        parent_room_id=parent_room_id,
        parent_state=parent_state,
        audience_parent_id_groups=audience_parent_id_groups,
    )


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


def _collect_authorized_destination_audience(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    parent_room_id: str,
    parent_state: RoomAudience,
    destination_states: Mapping[str, RoomAudience | None],
) -> set[frozenset[str]] | None:
    """Validate encryption, visibility, and audience for every destination room."""
    parent_joined = parent_state.history.joined_members.keys()
    audience: set[frozenset[str]] = set()
    for room_id, destination in destination_states.items():
        if (
            destination is None
            or client.user_id not in destination.history.joined_members
            or destination.history.visibility not in _SAFE_OUTPUT_HISTORY_VISIBILITIES
        ):
            return None
        for user_id in destination.members:
            if not is_persisted_managed_entity_id(user_id, config, runtime_paths):
                parent_ids = frozenset(parent_joined & equivalent_requester_ids(user_id, config, runtime_paths))
                if not parent_ids:
                    return None
                audience.add(parent_ids)
        parent_room = cached_room(client, parent_room_id)
        if parent_state.encrypted or (parent_room is not None and parent_room.encrypted):
            # Delivery still trusts the nio cache when populated; a stale clear entry is unsafe.
            dest_room = cached_room(client, room_id)
            if not destination.encrypted or (dest_room is not None and not dest_room.encrypted):
                return None
    return audience


async def room_audience_has_history(
    client: nio.AsyncClient,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    source: tuple[str, RoomAudience],
    output: tuple[str, RoomAudience],
    requester_id: str,
    timestamp: int,
) -> bool:
    """Check Matrix history policy, not whether devices hold keys for an encrypted event."""
    source_room_id, source_state = source
    output_room_id, output_state = output
    cached = cached_room(client, source_room_id)
    encrypted = source_state.encrypted or (cached is not None and cached.encrypted)
    if source_room_id == output_room_id:
        if not encrypted and source_state.history.visibility == "world_readable":
            # A public output can be read by people outside the membership snapshot.
            policy = source_state.history.visibility_event
            return policy is not None and policy["origin_server_ts"] < timestamp
        groups = {frozenset({member}) for member in output_state.members}
    else:
        groups = _collect_authorized_destination_audience(
            client,
            config,
            runtime_paths,
            parent_room_id=source_room_id,
            parent_state=source_state,
            destination_states={output_room_id: output_state},
        )
    if groups is None:
        return False
    if encrypted:
        # This is a history floor for opaque wire operations, not a decryption proof.
        # Shared history and account aliases do not grant old Megolm keys.
        accounts = {frozenset({member}) for member in output_state.members | {requester_id}}
        return await _all_joined_before(client, timestamp, source_room_id, source_state.history, accounts)
    if source_state.history.has_initial_visibility and source_state.history.visibility in ("shared", "world_readable"):
        return True
    return (
        await _allow_timestamps_for_audience(
            client,
            timestamp,
            parent_room_id=source_room_id,
            parent_state=source_state.history,
            audience_parent_id_groups=groups,
        )
        == CrossRoomForkDecision.ALLOWED
    )


async def authorize_cross_room_fork_access(
    *,
    client: nio.AsyncClient | None,
    config: Config,
    runtime_paths: RuntimePaths,
    hop: CrossRoomForkHop,
    requester_id: str | None,
    nonblocking: bool,
    output_room_id: str | None = None,
) -> CrossRoomForkAuthorization:
    """Authorize one cross-room parent segment and return any required post-cut visibility check."""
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

    destination_room_ids = dict.fromkeys((hop.target_room_id, effective_output_room_id))
    room_ids = dict.fromkeys((hop.parent_room_id, *destination_room_ids))
    snapshots = await asyncio.gather(*(read_room_audience(client, room_id) for room_id in room_ids))
    room_states = dict(zip(room_ids, snapshots, strict=True))
    parent_state = room_states[hop.parent_room_id]
    if parent_state is None or client.user_id not in parent_state.history.joined_members:
        return _DENIED
    parent_joined = parent_state.history.joined_members.keys()
    required_groups = {
        frozenset(parent_joined & equivalent_requester_ids(user_id, config, runtime_paths))
        for user_id in required_humans
    }
    if frozenset() in required_groups:
        return _DENIED

    destination_audience = _collect_authorized_destination_audience(
        client,
        config,
        runtime_paths,
        parent_room_id=hop.parent_room_id,
        parent_state=parent_state,
        destination_states={room_id: room_states[room_id] for room_id in destination_room_ids},
    )
    if destination_audience is None:
        return _DENIED
    allow_segment = None
    if not parent_state.history.has_initial_visibility:
        allow_segment = partial(
            _allow_parent_segment_for_audience,
            client,
            parent_room_id=hop.parent_room_id,
            parent_state=parent_state.history,
            audience_parent_id_groups=required_groups | destination_audience,
        )
    return CrossRoomForkAuthorization(CrossRoomForkDecision.ALLOWED, allow_segment=allow_segment)
