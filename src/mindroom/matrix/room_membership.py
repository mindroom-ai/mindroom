"""Application membership snapshots that never mutate nio's owned projection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary, WeakSet

import nio
from nio.durable import RecordKind, SyncRecord

from mindroom.entity_resolution import entity_identity_registry
from mindroom.logging_config import get_logger
from mindroom.matrix.joined_members import read_joined_members
from mindroom.matrix_identifiers import is_concrete_matrix_user_id, storable_matrix_id, valid_matrix_server_name

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = [
    "cached_joined_member_ids",
    "cached_member_ids",
    "capture_room_dispatch_evidence",
    "ensure_room_membership_synced",
    "invalidate_membership_lookups",
    "invalidate_room_dispatch_evidence",
    "joined_mention_entity_names",
    "observe_sync_room_changes",
    "remember_stop_reaction",
    "room_has_only",
    "room_membership_is_complete",
    "room_membership_snapshot",
]

logger = get_logger(__name__)

_STOP_REACTION_LIMIT = 64
_MEMBER_STATE_LIMIT = 128

type _ProjectedMembers = tuple[tuple[str, str | None, str | None, bool], ...]


@dataclass(frozen=True, slots=True)
class _RoomMembershipSnapshot:
    """One authoritative application lookup beside the projection it supplemented."""

    projected_members: _ProjectedMembers
    joined_user_ids: frozenset[str]
    display_names: tuple[tuple[str, str], ...]

    def agrees_with(self, room: nio.MatrixRoom) -> bool:
        """Whether nio's partial projection only gained members this lookup already holds.

        Sliding sync loads members lazily, so the projection keeps learning senders the lookup already found; a
        removed or changed entry, or a member the lookup did not find, means membership moved on.
        """
        current = _projected_members(room)
        if current == self.projected_members:
            return True
        before, after = set(self.projected_members), set(current)
        names = dict(self.display_names)
        return before <= after and all(
            user_id in self.joined_user_ids and not invited and names.get(user_id) == (display_name or None)
            for user_id, display_name, _avatar_url, invited in after - before
        )

    def can_reuse_for(self, record: SyncRecord) -> bool:
        """Whether this event changes neither the joined IDs nor the names in the lookup."""
        user_id = record.source.get("state_key")
        content = record.source.get("content")
        display_name = content.get("displayname") if isinstance(content, dict) else None
        # Malformed payloads reach here unvalidated and must settle, so anything unreadable is not a repeat.
        return (
            record.source.get("type") == "m.room.member"
            and isinstance(user_id, str)
            and isinstance(content, dict)
            and user_id in self.joined_user_ids
            and content.get("membership") == "join"
            and (display_name is None or isinstance(display_name, str))
            and (display_name or None) == dict(self.display_names).get(user_id)
        )


@dataclass(eq=False, slots=True, weakref_slot=True)
class _SourceObservation:
    event_ids: frozenset[str]
    replaced: bool = False


@dataclass(slots=True)
class _MembershipLookup:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    roster_revision: int = 0
    dispatch_revision: int = 0
    sources: WeakSet[_SourceObservation] = field(default_factory=WeakSet)
    snapshot: _RoomMembershipSnapshot | None = None
    member_states: OrderedDict[str, tuple[str, bytes]] = field(default_factory=OrderedDict)
    stop_reactions: deque[str] = field(default_factory=lambda: deque(maxlen=_STOP_REACTION_LIMIT))


# Room identity scopes both the account and its current membership lifetime.
# Values must not retain the weak key: nio resets and discarded clients release it.
_lookups: WeakKeyDictionary[nio.MatrixRoom, _MembershipLookup] = WeakKeyDictionary()


def _projected_members(room: nio.MatrixRoom) -> _ProjectedMembers:
    return tuple((user_id, user.display_name, user.avatar_url, user.invited) for user_id, user in room.users.items())


def room_membership_snapshot(room: nio.MatrixRoom) -> _RoomMembershipSnapshot | None:
    """Return an application lookup only while nio's projection agrees with it."""
    lookup = _lookups.get(room)
    if room.members_synced or lookup is None or lookup.snapshot is None:
        return None
    snapshot = lookup.snapshot
    return snapshot if snapshot.agrees_with(room) else None


def room_membership_is_complete(room: nio.MatrixRoom) -> bool:
    """Return whether application decisions have a complete membership snapshot."""
    return room.members_synced or room_membership_snapshot(room) is not None


def cached_joined_member_ids(room: nio.MatrixRoom) -> frozenset[str]:
    """Return application joined members, falling back to nio's partial projection."""
    snapshot = room_membership_snapshot(room)
    if snapshot is not None:
        return snapshot.joined_user_ids
    return frozenset(room.users).difference(room.invited_users)


def joined_mention_entity_names(
    client: nio.AsyncClient | None,
    room_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> frozenset[str] | None:
    """Expand only entities proven joined, including when the roster is partial or missing."""
    if client is None:
        return None
    room = client.rooms.get(room_id) if isinstance(client.rooms, Mapping) else None
    if not isinstance(room, nio.MatrixRoom):
        return frozenset()
    registry = entity_identity_registry(config, runtime_paths)
    return frozenset(
        name
        for user_id in cached_joined_member_ids(room)
        if (name := registry.current_entity_name_for_user_id(user_id, include_router=False)) is not None
    )


def cached_member_ids(room: nio.MatrixRoom) -> frozenset[str]:
    """Include invited members when checking who can participate in a room."""
    return cached_joined_member_ids(room).union(room.invited_users)


def capture_room_dispatch_evidence(
    client: nio.AsyncClient,
    room_id: str,
    *,
    source_event_id: str | None = None,
    reply_event_id: str | None = None,
) -> Callable[[], bool] | None:
    """Veto if this client observes a room change or a replacement of either watched event."""
    room = client.rooms.get(room_id)
    if not isinstance(room, nio.MatrixRoom) or room.own_user_id != client.user_id:
        return None
    lookup = _lookups.setdefault(room, _MembershipLookup())
    revision = lookup.dispatch_revision
    watched = frozenset(event_id for event_id in (source_event_id, reply_event_id) if event_id is not None)
    source = _SourceObservation(watched) if watched else None
    if source is not None:
        lookup.sources.add(source)

    def current() -> bool:
        return (
            client.rooms.get(room_id) is room
            and client.user_id == room.own_user_id
            and lookup.dispatch_revision == revision
            and (source is None or not source.replaced)
        )

    return current


def invalidate_room_dispatch_evidence(client: nio.AsyncClient, room_id: str) -> None:
    """Invalidate this room object's evidence as soon as its sync boundary is parsed."""
    if (room := client.rooms.get(room_id)) is not None and (lookup := _lookups.get(room)) is not None:
        lookup.snapshot = None
        lookup.roster_revision += 1
        lookup.dispatch_revision += 1
        lookup.member_states.clear()


def _event_id(value: object) -> str | None:
    event_id = storable_matrix_id(value)
    if (
        event_id is None
        or len(event_id) < 2
        or not event_id.startswith("$")
        or not event_id.isprintable()
        or " " in event_id
    ):
        return None
    return event_id


def remember_stop_reaction(room: nio.MatrixRoom, event_id: str) -> None:
    """Keep an acknowledged own Stop reaction for the lifetime of this room object."""
    if (valid_id := _event_id(event_id)) is not None:
        reactions = _lookups.setdefault(room, _MembershipLookup()).stop_reactions
        if valid_id not in reactions:
            reactions.append(valid_id)


def _replacement_target(source: Mapping[str, object]) -> str | None:
    content = source.get("content")
    relation = content.get("m.relates_to") if isinstance(content, dict) else None
    if isinstance(relation, dict) and relation.get("rel_type") == "m.replace":
        target = relation.get("event_id")
        return target if isinstance(target, str) else None
    return None


def _is_stop_cleanup(record: SyncRecord, room: nio.MatrixRoom, lookup: _MembershipLookup) -> bool:
    source = record.source
    content = source.get("content")
    if (
        record.kind is not RecordKind.TIMELINE
        or record.room_id != room.room_id
        or record.clear is not None
        or record.membership is not None
        or source.get("type") != "m.room.redaction"
        or source.get("sender") != room.own_user_id
        or source.get("room_id", room.room_id) != room.room_id
        or "state_key" in source
        or type(source.get("origin_server_ts")) is not int
        or not isinstance(content, dict)
        or _replacement_target(source) is not None
    ):
        return False
    # Room v11 moved redacts into content; do not prefer either field on a conflict.
    target = _event_id(content.get("redacts", source.get("redacts")))
    redaction = _event_id(source.get("event_id"))
    return (
        target is not None
        and target in lookup.stop_reactions
        and ("redacts" not in source or source["redacts"] == target)
        and redaction is not None
        and redaction != target
        and all(target not in observation.event_ids for observation in lookup.sources)
    )


def _observed_room_changes(
    records: Iterable[SyncRecord],
) -> tuple[dict[str | None, list[SyncRecord]], dict[str | None, set[str]]]:
    records_by_room: dict[str | None, list[SyncRecord]] = {}
    replacements: dict[str | None, set[str]] = {}
    for record in records:
        source = record.clear if record.clear is not None else record.source
        if record.kind is RecordKind.TIMELINE:
            target = _replacement_target(source) or _replacement_target(record.source)
            if target is not None:
                replacements.setdefault(record.room_id, set()).add(target)
        if (
            record.membership is not None
            or record.kind is RecordKind.LOSS
            or record.kind is RecordKind.STATE
            # A timeline redaction may remove privacy state even without a state key.
            or source.get("type") in ("m.room.member", "m.room.redaction")
            # Timeline state can also carry privacy rules, including plugin-defined policies.
            or "state_key" in source
        ):
            records_by_room.setdefault(record.room_id, []).append(record)
    return records_by_room, replacements


def invalidate_membership_lookups(records: Iterable[SyncRecord], *, account_id: str) -> None:
    """Invalidate active room and source observations before durable admission."""
    records_by_room, replacements = _observed_room_changes(records)
    if not records_by_room and not replacements:
        return
    for room, lookup in tuple(_lookups.items()):
        if room.own_user_id != account_id:
            continue
        _apply_room_changes(room, lookup, records_by_room.get(room.room_id, ()), replacements.get(room.room_id))


def _joined_state_identity(source: Mapping[str, object]) -> tuple[str, bytes] | None:
    """Identify a complete join without relying on roster fields or volatile unsigned metadata."""
    event_id = _event_id(source.get("event_id"))
    sender = storable_matrix_id(source.get("sender"))
    timestamp = source.get("origin_server_ts")
    content = source.get("content")
    unsigned = source.get("unsigned", {})
    if (
        event_id is None
        or sender is None
        or not is_concrete_matrix_user_id(sender)
        or type(timestamp) is not int
        or not isinstance(content, dict)
        or content.get("membership") != "join"
        or not isinstance(unsigned, dict)
        or "redacted_because" in unsigned
    ):
        return None
    # Changed content, including a stripped redacted body with the same ID, is not a repeat.
    try:
        payload = json.dumps((sender, timestamp, content), sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return None
    return event_id, hashlib.sha256(payload.encode()).digest()


def _repeats_member_state(lookup: _MembershipLookup, record: SyncRecord, *, parsed: bool) -> bool:
    source = record.clear if record.clear is not None else record.source
    event_type = source.get("type")
    if record.membership is not None or record.kind is RecordKind.LOSS or event_type == "m.room.redaction":
        lookup.member_states.clear()
    if event_type != "m.room.member":
        return False
    user_id = storable_matrix_id(source.get("state_key"))
    if (
        user_id is None
        or not is_concrete_matrix_user_id(user_id)
        or not valid_matrix_server_name(user_id.split(":", 1)[1])
    ):
        lookup.member_states.clear()
        return False
    identity = (
        _joined_state_identity(source)
        if record.kind is RecordKind.STATE
        and record.membership is None
        and record.clear is None
        and source.get("room_id", record.room_id) == record.room_id
        else None
    )
    if identity is not None and lookup.member_states.get(user_id) == identity:
        lookup.member_states.move_to_end(user_id)
        return True
    lookup.member_states.pop(user_id, None)
    # A delayed durable replay can invalidate evidence, but cannot establish which state the live client saw last.
    if parsed and identity is not None:
        lookup.member_states[user_id] = identity
        if len(lookup.member_states) > _MEMBER_STATE_LIMIT:
            lookup.member_states.popitem(last=False)
    return False


def _apply_room_changes(
    room: nio.MatrixRoom,
    lookup: _MembershipLookup,
    records: Iterable[SyncRecord],
    targets: set[str] | None,
    *,
    parsed: bool = False,
) -> None:
    if targets:
        for source in tuple(lookup.sources):
            if not source.event_ids.isdisjoint(targets):
                source.replaced = True
    room_records = [
        record for record in records if not lookup.stop_reactions or not _is_stop_cleanup(record, room, lookup)
    ]
    if not room_records:
        return
    snapshot = lookup.snapshot
    if (
        snapshot is None
        or not snapshot.agrees_with(room)
        or not all(
            record.membership is None and record.kind is not RecordKind.LOSS and snapshot.can_reuse_for(record)
            for record in room_records
        )
    ):
        lookup.snapshot = None
        lookup.roster_revision += 1
    for record in room_records:
        if not _repeats_member_state(lookup, record, parsed=parsed):
            lookup.dispatch_revision += 1


def _parsed_records(kind: RecordKind, room_id: str, events: Iterable[object]) -> Iterable[SyncRecord]:
    for event in events:
        if isinstance(event, nio.SlidingSyncStateStub):
            yield SyncRecord(kind, room_id, {"type": event.type, "state_key": event.state_key})
        elif isinstance(event, (nio.Event, nio.BadEvent, nio.UnknownBadEvent)):
            # Use the wire source, including relations on events that have not been decrypted yet.
            yield SyncRecord(kind, room_id, event.source)


def observe_sync_room_changes(
    client: nio.AsyncClient,
    room_id: str,
    *,
    state: Iterable[object],
    timeline: Iterable[object],
) -> None:
    """Apply parsed incremental vetoes before the durable ingestion pump can stall."""
    room = client.rooms.get(room_id)
    if room is None or room.own_user_id != client.user_id:
        return
    records, replacements = _observed_room_changes(
        chain(
            _parsed_records(RecordKind.STATE, room_id, state),
            _parsed_records(RecordKind.TIMELINE, room_id, timeline),
        ),
    )
    if room_id in records or room_id in replacements:
        lookup = _lookups.setdefault(room, _MembershipLookup())
        _apply_room_changes(room, lookup, records.get(room_id, ()), replacements.get(room_id), parsed=True)


async def ensure_room_membership_synced(
    client: nio.AsyncClient,
    room: nio.MatrixRoom,
    *,
    sender_id: str,
    failure_level: Callable[[bool], int] = lambda _: logging.WARNING,
) -> bool:
    """Reuse or fetch application membership without certifying nio's crypto projection."""
    if room_membership_is_complete(room):
        return True
    lookup = _lookups.setdefault(room, _MembershipLookup())
    async with lookup.lock:
        # A membership change synced during a lookup makes its answer stale; the lookup runs again, 3 times at most.
        for _ in range(3):
            if room_membership_is_complete(room):
                return True
            projected_members = _projected_members(room)
            revision = lookup.roster_revision
            try:
                response = await read_joined_members(client, room.room_id)
            except Exception as exc:
                response = exc
            if not isinstance(response, nio.JoinedMembersResponse):
                timed_out = isinstance(response, TimeoutError)
                logger.log(
                    failure_level(timed_out),
                    "authoritative_room_membership_fetch_failed",
                    room_id=room.room_id,
                    sender_id=sender_id,
                    error="TimeoutError" if timed_out else str(response),
                    **({"phase": "joined_members"} if timed_out else {}),
                )
                return False
            # An ordinary nio client can complete its own projection during lookup.
            if not room.members_synced:
                if revision != lookup.roster_revision or projected_members != _projected_members(room):
                    continue
                lookup.snapshot = _RoomMembershipSnapshot(
                    projected_members=projected_members,
                    joined_user_ids=frozenset(member.user_id for member in response.members),
                    display_names=tuple(
                        (member.user_id, member.display_name) for member in response.members if member.display_name
                    ),
                )
            logger.info(
                "authoritative_room_membership_refreshed",
                room_id=room.room_id,
                sender_id=sender_id,
                cached_member_count=len(projected_members),
                refreshed_member_count=len(response.members),
            )
            return True
        return False


def room_has_only(config: Config, room: nio.MatrixRoom, member_ids: set[str]) -> bool:
    """Return whether complete membership, including every invite, is exactly ``member_ids``."""
    # The joined-member refresh never lists invites, so invites come from the synced projection.
    # MindRoom's classic sync filter never loads members lazily, so that projection holds every invite.
    # Sliding sync loads members lazily, so only the server's joined and invited counts can reveal an unseen invite.
    # Without both counts, nio's member_count falls back to the projection size.
    summary = room.summary
    has_server_counts = (
        summary is not None and summary.joined_member_count is not None and summary.invited_member_count is not None
    )
    return (
        room_membership_is_complete(room)
        and (has_server_counts or config.matrix_sync.mode == "classic")
        and room.member_count == len(member_ids)
        and cached_member_ids(room) == member_ids
    )
