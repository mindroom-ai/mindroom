"""Authoritative in-memory room-membership grants for entity replies."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import nio

from mindroom.access_policy import resolve_responder_access
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.logging_config import get_logger
from mindroom.matrix.joined_members import read_joined_members
from mindroom.matrix.state import matrix_state_for_runtime
from mindroom.requester_identity import equivalent_requester_ids, resolve_human_requester_alias

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["AgentReplyMembershipIndex", "RefreshOutcome", "agent_reply_membership_policy_changed"]

logger = get_logger(__name__)

# Every bot syncs on its own, so the bot answering a message can see its sender join before the room's
# observer's sync applies that join here. A denial then waits this long for the observer to catch up.
_JOIN_LAG_GRACE_SECONDS = 15.0
# A finished wait is remembered this long, so each wait stays bounded and a later join gets a fresh one.
_JOIN_LAG_RETENTION_SECONDS = 4 * _JOIN_LAG_GRACE_SECONDS
_JOIN_LAG_MAX_TRACKED = 4096

type _ResponderMembershipPolicySignature = tuple[str, bool, tuple[str, ...]]
type _AgentReplyMembershipPolicySignature = tuple[_ResponderMembershipPolicySignature, ...]
# How a refresh ended: it published every answer, published with a read still failing, published answers that
# newer evidence already outdates, or an invalidation voided it.
type RefreshOutcome = Literal["published", "read_failed", "superseded", "voided"]


def _agent_reply_membership_policy_signature(
    config: Config,
) -> _AgentReplyMembershipPolicySignature:
    """Return the configured room grants that determine membership snapshots.

    The owner account's entry is always present. Unset, `router.access` means the members of the room asked in, so
    every room an observer has joined gets a row, which the plugin room API and computer checks read for any room.
    """
    entity_names = (*config.agents, *config.teams, ROUTER_AGENT_NAME)
    return tuple(
        sorted(
            (
                entity_name,
                access.current_room_members,
                tuple(sorted(access.members_of_rooms)),
            )
            for entity_name in entity_names
            for access in (resolve_responder_access(config, entity_name),)
        ),
    )


def agent_reply_membership_policy_changed(
    current: Config,
    replacement: Config,
) -> bool:
    """Return whether a config replacement changes membership snapshot inputs."""
    return _agent_reply_membership_policy_signature(current) != _agent_reply_membership_policy_signature(replacement)


def _referenced_room_keys(signature: _AgentReplyMembershipPolicySignature) -> tuple[str, ...]:
    """Return distinct managed grant-room keys in deterministic order."""
    return tuple(sorted({room_key for _, _, room_keys in signature for room_key in room_keys}))


def _requires_current_room_memberships(signature: _AgentReplyMembershipPolicySignature) -> bool:
    """Return whether any active responder policy reads current-room membership."""
    return any(current_room_members for _, current_room_members, _ in signature)


@dataclass(frozen=True, slots=True)
class _GrantRoomMembership:
    """One room's stable identity and joined-user snapshot, with a room key when it is a managed grant room."""

    room_key: str | None
    room_id: str | None
    ready: bool
    raw_joined_user_ids: frozenset[str] = frozenset()
    # The account whose members read built the row and whose live membership events alone change it.
    observer_user_id: str | None = None


@dataclass(frozen=True, slots=True)
class _AgentReplyMembershipSnapshot:
    """One atomically published view of every configured grant room."""

    policy_signature: _AgentReplyMembershipPolicySignature | None = None
    rooms: tuple[_GrantRoomMembership, ...] = ()
    refresh_required: bool = True
    # Refresh supplies the exact joined set; local uncertainty adds only the
    # affected room until the next refresh. None means discovery is unknown.
    possible_joined_room_ids: frozenset[str] | None = None


class AgentReplyMembershipIndex:
    """Own the process-local membership state used by reply authorization."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._snapshot = _AgentReplyMembershipSnapshot()
        # Set and replaced by each publication, so a waiter wakes for the first one after it began waiting.
        self._published = asyncio.Event()
        self._desired_signature: _AgentReplyMembershipPolicySignature | None = None
        # Invalidations and unready marks advance this, so a refresh that queried Matrix before one never publishes.
        self._epoch = 0
        self._refresh_lock = asyncio.Lock()
        # Live transitions seen while a refresh queries Matrix, which it replays onto its answers before publishing.
        self._refresh_transitions: list[_LiveTransition] | None = None
        # Rooms an account reported joining while a refresh queries Matrix, whose room lists may predate the join.
        self._refresh_joined_room_ids: set[str] = set()
        # (room ID, requester) to when a denial first waited for the observer's view of that join.
        self._join_lag_started: dict[tuple[str, str], float] = {}
        # Rooms whose ready rows may trail a join the observer has not applied yet, which the next refresh reads again.
        self._reread_room_ids: set[str] = set()
        self._clock = clock

    @property
    def snapshot(self) -> _AgentReplyMembershipSnapshot:
        """Return the current immutable snapshot."""
        return self._snapshot

    def _publish(self, snapshot: _AgentReplyMembershipSnapshot) -> None:
        """Replace the snapshot and wake every check waiting for the next one."""
        self._snapshot = snapshot
        self._published.set()
        self._published = asyncio.Event()

    async def wait_for_publication(self) -> None:
        """Wait until the next snapshot is published."""
        await self._published.wait()

    def needs_refresh(self, config: Config) -> bool:
        """Return whether room-backed grants need an authoritative rebuild, or a room needs reading again."""
        signature = _agent_reply_membership_policy_signature(config)
        if not _referenced_room_keys(signature) and not _requires_current_room_memberships(signature):
            return False
        return (
            self._snapshot.policy_signature != signature
            or self._snapshot.refresh_required
            or bool(self._reread_room_ids)
        )

    def is_allowed(
        self,
        sender_id: str,
        joined_rooms: Sequence[str],
        config: Config,
        runtime_paths: RuntimePaths,
    ) -> bool:
        """Return whether a sender is joined to any ready configured grant room."""
        snapshot = self._snapshot
        if snapshot.policy_signature != _agent_reply_membership_policy_signature(config):
            return False
        allowed_room_keys = frozenset(joined_rooms)
        return any(
            room.ready
            and room.room_key in allowed_room_keys
            and _raw_membership_matches_sender(room.raw_joined_user_ids, sender_id, config, runtime_paths)
            for room in snapshot.rooms
        )

    def is_current_room_member(
        self,
        sender_id: str,
        room_id: str,
        config: Config,
        runtime_paths: RuntimePaths,
    ) -> bool:
        """Return whether the authoritative snapshot joins a sender to one current room."""
        snapshot = self._snapshot
        if snapshot.policy_signature != _agent_reply_membership_policy_signature(config):
            return False
        return any(
            room.ready
            and room.room_id == room_id
            and _raw_membership_matches_sender(room.raw_joined_user_ids, sender_id, config, runtime_paths)
            for room in snapshot.rooms
        )

    def cojoined_rooms_by_user_id(self, user_id: str, config: Config) -> dict[str, str]:
        """Map each exact MXID to one ready room it shares with the given account under the current policy."""
        snapshot = self._snapshot
        if snapshot.policy_signature != _agent_reply_membership_policy_signature(config):
            return {}
        return {
            peer_id: room.room_id
            for room in snapshot.rooms
            if room.ready and room.room_id is not None and user_id in room.raw_joined_user_ids
            for peer_id in room.raw_joined_user_ids
        }

    def knows_joined_rooms(self) -> bool:
        """Return whether the snapshot knows the observers' rooms, which an invalidation or a failed room list unsets."""
        return self._snapshot.possible_joined_room_ids is not None

    def _misses_member(self, sender_id: str, room_id: str, config: Config, runtime_paths: RuntimePaths) -> bool:
        """Return whether the snapshot holds one room ready without a sender, as before the observer applies their join.

        The room's observer applies a join from its own sync, which can trail the room's live roster.
        """
        snapshot = self._snapshot
        return (
            snapshot.policy_signature == _agent_reply_membership_policy_signature(config)
            and any(room.ready and room.room_id == room_id for room in snapshot.rooms)
            and not self.is_current_room_member(sender_id, room_id, config, runtime_paths)
        )

    def may_observe_join_lag(self, sender_id: str, room_id: str, config: Config, runtime_paths: RuntimePaths) -> bool:
        """Return whether candidate authorization could start or clear this requester's join wait."""
        # A stale row may conservatively require a scan; it cannot make us skip one.
        return any(
            room.ready
            and room.room_id == room_id
            and not _raw_membership_matches_sender(
                room.raw_joined_user_ids,
                resolve_human_requester_alias(sender_id, config, runtime_paths),
                config,
                runtime_paths,
            )
            for room in self._snapshot.rooms
        )

    async def refresh_until_member(
        self,
        sender_id: str,
        room_id: str,
        config: Config,
        runtime_paths: RuntimePaths,
        refresh: Callable[[], Awaitable[None]],
    ) -> None:
        """Refresh through ``refresh`` until the room's ready row holds ``sender_id``, twice at most, reading ``room_id`` again while it does not.

        The room's live roster just showed the sender joined. Only that room is read again; the other ready rooms
        stay. The room's observer applies a join from its own sync, which can trail the room's live roster, and a
        refresh already in flight may have read the room before the join, so one more follows it.
        """
        for _ in range(2):
            if self._misses_member(sender_id, room_id, config, runtime_paths):
                self._reread_room_ids.add(room_id)
            await refresh()
            if not self._misses_member(sender_id, room_id, config, runtime_paths):
                return

    def awaits_observer_join(
        self,
        sender_id: str,
        room_id: str,
        observed_joined_user_ids: frozenset[str],
        *,
        room_keys: Sequence[str],
        current_room: bool,
        config: Config,
        runtime_paths: RuntimePaths,
    ) -> bool:
        """Return whether a denial in this room should wait briefly for the room's observer to apply a join.

        ``observed_joined_user_ids`` is the answering bot's own roster for the room. It never grants
        access: the snapshot stays the only grant, and this only defers settling a denial while a
        ready snapshot of the same room lacks a sender that bot has already seen join. The wait is
        bounded per room and requester, so a sender whose join never arrives cannot stall the room.
        """
        snapshot = self._snapshot
        if snapshot.policy_signature != _agent_reply_membership_policy_signature(config):
            return False
        grant_room_keys = frozenset(room_keys)
        if not any(
            room.ready and room.room_id == room_id and (current_room or room.room_key in grant_room_keys)
            for room in snapshot.rooms
        ):
            return False
        key = (room_id, sender_id)
        if not _raw_membership_matches_sender(observed_joined_user_ids, sender_id, config, runtime_paths):
            self._join_lag_started.pop(key, None)  # this bot saw them leave, so a later join waits afresh
            return False
        now = self._clock()
        started = self._join_lag_started.get(key)
        if started is None or now - started >= _JOIN_LAG_RETENTION_SECONDS:
            self._join_lag_started = {
                tracked: first
                for tracked, first in self._join_lag_started.items()
                if now - first < _JOIN_LAG_RETENTION_SECONDS
            }
            if len(self._join_lag_started) >= _JOIN_LAG_MAX_TRACKED:
                return False
            self._join_lag_started[key] = started = now
        return now - started < _JOIN_LAG_GRACE_SECONDS

    def grants_pending(
        self,
        config: Config,
        *,
        joined_rooms: Sequence[str],
        current_room_id: str | None,
    ) -> bool:
        """Return whether any relevant grant still lacks authoritative membership."""
        if not joined_rooms and current_room_id is None:
            return False
        snapshot = self._snapshot
        if snapshot.policy_signature != _agent_reply_membership_policy_signature(config):
            return True
        ready_keys = {room.room_key for room in snapshot.rooms if room.ready}
        if any(room_key not in ready_keys for room_key in joined_rooms):
            return True
        if current_room_id is None:
            return False
        # Another responder's unready named row cannot override proven absence.
        if snapshot.possible_joined_room_ids is not None and current_room_id not in snapshot.possible_joined_room_ids:
            return False
        return not any(room.ready for room in snapshot.rooms if room.room_id == current_room_id)

    def invalidate(self, config: Config, *, reason: str) -> None:
        """Revoke every room-backed grant until an authoritative refresh succeeds."""
        previous_rooms = {room.room_key: room for room in self._snapshot.rooms}
        signature = _agent_reply_membership_policy_signature(config)
        room_keys = _referenced_room_keys(signature)
        requires_current_rooms = _requires_current_room_memberships(signature)
        self._desired_signature = signature
        self._epoch += 1
        grant_rooms = tuple(
            _GrantRoomMembership(
                room_key=room_key,
                room_id=previous_rooms[room_key].room_id if room_key in previous_rooms else None,
                ready=False,
            )
            for room_key in room_keys
        )
        grant_room_ids = {room.room_id for room in grant_rooms}
        current_rooms = (
            tuple(
                replace(room, ready=False, raw_joined_user_ids=frozenset())
                for room in self._snapshot.rooms
                if room.room_key is None and room.room_id not in grant_room_ids
            )
            if requires_current_rooms
            else ()
        )
        self._publish(
            _AgentReplyMembershipSnapshot(
                policy_signature=signature,
                rooms=(*grant_rooms, *current_rooms),
                refresh_required=bool(room_keys) or requires_current_rooms,
            ),
        )
        logger.info(
            "agent_reply_memberships_invalidated",
            reason=reason,
            grant_room_count=len(room_keys),
        )

    def forget_joined_rooms(self) -> None:
        """Hold no room proven absent until a refresh: a running account that does not observe yet may be in it."""
        self._publish(replace(self._snapshot, refresh_required=True, possible_joined_room_ids=None))

    def invalidate_observer(self, config: Config, observer_user_id: str, *, reason: str) -> None:
        """Revoke the grants of the rooms one account observes, and its say in which rooms exist, until a refresh.

        Its sync lost history or restarted, or the account is stopping, so its view of those rooms may have missed
        a change. A refresh in flight may hold that account's answers and never publishes.
        """
        signature = _agent_reply_membership_policy_signature(config)
        if self._desired_signature != signature or self._snapshot.policy_signature != signature:
            self.invalidate(config, reason=reason)
            return
        self._epoch += 1
        self._publish(
            replace(
                self._snapshot,
                rooms=tuple(
                    replace(room, ready=False, raw_joined_user_ids=frozenset())
                    if room.observer_user_id == observer_user_id
                    else room
                    for room in self._snapshot.rooms
                ),
                refresh_required=True,
                possible_joined_room_ids=None,
            ),
        )
        logger.info("agent_reply_memberships_observer_invalidated", reason=reason, observer_user_id=observer_user_id)

    def mark_room_unready(
        self,
        config: Config,
        runtime_paths: RuntimePaths,
        room_id: str,
        *,
        observer_user_id: str,
        reason: str,
        joined: bool = False,
    ) -> bool:
        """Fail one room closed until its members can be read again, when ``observer_user_id`` observes it.

        A room without a row gets an unready one, and a room the snapshot holds unjoined counts as possibly joined;
        both ask the next refresh to read it. Another account's ready row for the room stays as it is.
        The account having ``joined`` the room is discovery evidence only: it changes just a room held unjoined,
        and a refresh in flight notes it, because its room lists may predate the join.
        """
        signature = _agent_reply_membership_policy_signature(config)
        snapshot = self._snapshot
        if self._desired_signature != signature or snapshot.policy_signature != signature:
            return False
        possible_room_ids = snapshot.possible_joined_room_ids
        if joined and self._refresh_transitions is not None:
            self._refresh_joined_room_ids.add(room_id)
        if joined and (possible_room_ids is None or room_id in possible_room_ids):
            return False
        if not joined and self._refresh_transitions is not None:
            # The refresh in flight may be pinning the room to this account, which no published row shows yet.
            self._refresh_transitions.append(_LiveTransition(room_id, None, observer_user_id))
        state = matrix_state_for_runtime(runtime_paths)
        matching_room_keys = {
            room_key
            for room_key in _referenced_room_keys(signature)
            if (managed_room := state.rooms.get(room_key)) is not None and managed_room.room_id == room_id
        }
        room_has_row = any(room.room_id == room_id or room.room_key in matching_room_keys for room in snapshot.rooms)
        if not room_has_row and not _requires_current_room_memberships(signature):
            return False
        observed_rooms = tuple(
            room
            for room in snapshot.rooms
            if room.ready and room.room_id == room_id and room.observer_user_id == observer_user_id
        )
        if room_has_row and not observed_rooms and (possible_room_ids is None or room_id in possible_room_ids):
            return False

        self._epoch += 1
        unready_rooms = observed_rooms if room_has_row else (_GrantRoomMembership(None, room_id, ready=False),)
        self._publish(
            replace(
                snapshot,
                rooms=(
                    *(
                        replace(room, ready=False, raw_joined_user_ids=frozenset()) if room in observed_rooms else room
                        for room in snapshot.rooms
                    ),
                    *(() if room_has_row else unready_rooms),
                ),
                refresh_required=True,
                possible_joined_room_ids=None if possible_room_ids is None else possible_room_ids | {room_id},
            ),
        )
        for unready_room in unready_rooms:
            logger.warning(
                "agent_reply_grant_room_unready",
                room_key=unready_room.room_key,
                room_id=room_id,
                readiness="unready",
                reason=reason,
            )
        return True

    async def refresh(
        self,
        config: Config,
        runtime_paths: RuntimePaths,
        observers: Callable[[], tuple[Sequence[nio.AsyncClient], Callable[[str, Sequence[str]], str | None], bool]],
    ) -> RefreshOutcome:
        """Atomically replace membership state from authoritative Matrix queries, each room read by one observer.

        ``observers`` returns the observing accounts' clients, ``pick_observer``, and whether every running account
        observes. It is asked once this refresh holds the refresh lock, together with the epoch, so a refresh that
        waited for another one never reads through an account that stopped observing meanwhile.
        The room lists prove a room absent only when, at publication, every running account observes and was read.
        A room keeps the observer its row names while that account is among the clients and its own answer lists the
        room; else ``pick_observer(room_id, joined_user_ids)`` picks one among the accounts whose answers list it,
        None when there is none.
        """
        signature = _agent_reply_membership_policy_signature(config)
        if self._desired_signature is None:
            self._desired_signature = signature
        elif self._desired_signature != signature:
            self.invalidate(config, reason="policy_changed_before_refresh")
        async with self._refresh_lock:
            expected_epoch = self._epoch
            clients, pick_observer, _ = observers()
            reread, self._reread_room_ids = self._reread_room_ids, set()
            snapshot = self._snapshot
            previous_rooms = (
                tuple(room for room in snapshot.rooms if room.room_id not in reread)
                if snapshot.policy_signature == signature and (reread or snapshot.refresh_required)
                else ()
            )
            self._refresh_transitions = transitions = []
            self._refresh_joined_room_ids.clear()
            try:
                candidate = await _build_authoritative_snapshot(
                    runtime_paths,
                    clients,
                    pick_observer,
                    signature=signature,
                    previous_rooms=previous_rooms,
                    pinned_observers={
                        room.room_id: room.observer_user_id
                        for room in snapshot.rooms
                        if room.room_id is not None and room.observer_user_id is not None
                    },
                )
            finally:
                self._refresh_transitions = None
            if self._desired_signature != signature or self._epoch != expected_epoch:
                return "voided"
            candidate = _replay_refresh_transitions(candidate, self._snapshot, signature, transitions)
            now_clients, _, complete = observers()
            superseded = [client.user_id for client in now_clients] != [client.user_id for client in clients]
            possible_room_ids = candidate.possible_joined_room_ids
            if not complete or superseded:
                # A running account does not observe yet, or one began to meanwhile: its rooms are in no room list.
                candidate = replace(candidate, refresh_required=True, possible_joined_room_ids=None)
            elif possible_room_ids is not None and not self._refresh_joined_room_ids <= possible_room_ids:
                # An account joined a room after its room list was read: the room waits for the next read.
                possible_room_ids |= self._refresh_joined_room_ids
                candidate = replace(candidate, refresh_required=True, possible_joined_room_ids=possible_room_ids)
                superseded = True
            self._publish(candidate)
            for room in candidate.rooms:
                if room.ready and room.room_key is not None:
                    logger.info(
                        "agent_reply_grant_room_ready",
                        room_key=room.room_key,
                        room_id=room.room_id,
                        readiness="ready",
                        member_count=len(room.raw_joined_user_ids),
                    )
            return "superseded" if superseded else "read_failed" if candidate.refresh_required else "published"

    def apply_member_event(
        self,
        config: Config,
        room_id: str,
        event: nio.RoomMemberEvent,
        *,
        control_user_id: str,
    ) -> bool:
        """Apply one live membership transition from ``control_user_id``'s sync to the ready rows it observes."""
        signature = _agent_reply_membership_policy_signature(config)
        if self._desired_signature != signature:
            return False
        transition = _LiveTransition(room_id, event, control_user_id)
        if self._refresh_transitions is not None:
            # The refresh in flight replays this onto its answers instead of
            # being voided by it, so room setup's own joins cannot discard it.
            self._refresh_transitions.append(transition)

        snapshot = self._snapshot
        if snapshot.policy_signature != signature:
            return False
        applied = _snapshot_after_transition(snapshot, signature, transition)
        if applied is None:
            return False
        snapshot, changed_room_keys = applied
        self._publish(snapshot)
        for room_key in changed_room_keys:
            logger.info(
                "agent_reply_grant_room_membership_transition",
                room_key=room_key,
                room_id=room_id,
                membership=event.membership,
                transition=("grant" if event.membership == "join" else "revoke"),
            )
        return True


@dataclass(frozen=True, slots=True)
class _LiveTransition:
    """One membership event from an account's live sync, or with no event, that account's lost view of the room."""

    room_id: str
    event: nio.RoomMemberEvent | None
    control_user_id: str


def _snapshot_after_transition(
    snapshot: _AgentReplyMembershipSnapshot,
    signature: _AgentReplyMembershipPolicySignature,
    transition: _LiveTransition,
) -> tuple[_AgentReplyMembershipSnapshot, list[str | None]] | None:
    """Return the snapshot after one transition and the room keys it changed, or None when it changes nothing."""
    room_id = transition.room_id
    # A row without a room ID is an unready room no transition can grant in;
    # the refresh that resolves it reads Matrix after this transition or replays it.
    if any(room.room_id == room_id for room in snapshot.rooms):
        updated_rooms = tuple(_apply_transition_to_room(room, transition) for room in snapshot.rooms)
        changed_room_keys = [
            previous.room_key
            for previous, updated in zip(snapshot.rooms, updated_rooms, strict=True)
            if previous != updated
        ]
    elif _requires_current_room_memberships(signature):
        updated_rooms = (*snapshot.rooms, _GrantRoomMembership(room_key=None, room_id=room_id, ready=False))
        changed_room_keys = [None]
    else:
        return None

    possible_joined_room_ids = (
        None if snapshot.possible_joined_room_ids is None else snapshot.possible_joined_room_ids | {room_id}
    )
    if not changed_room_keys and possible_joined_room_ids == snapshot.possible_joined_room_ids:
        return None
    updated_snapshot = replace(
        snapshot,
        rooms=updated_rooms,
        # A live transition never ends a pending rebuild: only a refresh that answered everything does.
        refresh_required=snapshot.refresh_required or any(not room.ready for room in updated_rooms),
        possible_joined_room_ids=possible_joined_room_ids,
    )
    return updated_snapshot, changed_room_keys


def _replay_refresh_transitions(
    candidate: _AgentReplyMembershipSnapshot,
    published: _AgentReplyMembershipSnapshot,
    signature: _AgentReplyMembershipPolicySignature,
    transitions: list[_LiveTransition],
) -> _AgentReplyMembershipSnapshot:
    """Return a refreshed candidate after the live transitions recorded while it queried Matrix."""
    answered = {_row_identity(room): room for room in candidate.rooms}
    for transition in transitions:
        applied = _snapshot_after_transition(candidate, signature, transition)
        if applied is not None:
            candidate = applied[0]
    # Nothing orders a recorded transition against Matrix's answer for its
    # room. A departure only denies, so it always applies. A join of someone
    # the answer lacks may predate a kick the answer already holds and the
    # observer has not seen yet, so it must not grant on its own: that room
    # keeps its published row instead. A ready published row of the same
    # observer is that observer's own view, which every ready room relies on
    # between refreshes and which already holds every recorded transition;
    # without one the room stays unready until the next refresh answers it.
    published_ready_rooms = {_row_identity(room): room for room in published.rooms if room.ready}
    rooms: list[_GrantRoomMembership] = []
    for room in candidate.rooms:
        key = _row_identity(room)
        answer = answered.get(key)
        if answer is None or not answer.ready:
            # Replay never makes a row ready, so a row Matrix did not answer ready stays as it is.
            rooms.append(room)
        elif not room.ready:
            # Only the observer's own departure, or its lost view of the room, makes an answered row unready.
            rooms.append(_unready_room(room.room_key, room.room_id, reason="control_client_departed"))
        elif room.raw_joined_user_ids <= answer.raw_joined_user_ids:
            rooms.append(room)
        elif key in published_ready_rooms:
            rooms.append(published_ready_rooms[key])
        else:
            rooms.append(_unready_room(room.room_key, room.room_id, reason="live_join_unconfirmed"))
    return replace(
        candidate,
        rooms=tuple(rooms),
        refresh_required=candidate.refresh_required or any(not room.ready for room in rooms),
    )


def _row_identity(room: _GrantRoomMembership) -> tuple[str | None, str | None, str | None]:
    """Return what makes two rows the same room under the same observer."""
    return room.room_key, room.room_id, room.observer_user_id


def _apply_transition_to_room(room: _GrantRoomMembership, transition: _LiveTransition) -> _GrantRoomMembership:
    """Return one room's row after a transition, which changes it only when the row's observer reported it.

    Another account's copy of an event is not ordered against the observer's read, and nothing would correct a
    departure it applied after the person re-joined.
    """
    event = transition.event
    if room.room_id != transition.room_id or room.observer_user_id != transition.control_user_id:
        return room
    if event is None or (event.state_key == transition.control_user_id and event.membership != "join"):
        return replace(room, ready=False, raw_joined_user_ids=frozenset())
    if not room.ready:
        return room
    raw_joined_user_ids = set(room.raw_joined_user_ids)
    if event.membership == "join":
        raw_joined_user_ids.add(event.state_key)
    else:
        raw_joined_user_ids.discard(event.state_key)
    return replace(room, raw_joined_user_ids=frozenset(raw_joined_user_ids))


async def _build_authoritative_snapshot(
    runtime_paths: RuntimePaths,
    clients: Sequence[nio.AsyncClient],
    pick_observer: Callable[[str, Sequence[str]], str | None],
    *,
    signature: _AgentReplyMembershipPolicySignature,
    previous_rooms: tuple[_GrantRoomMembership, ...],
    pinned_observers: dict[str, str],
) -> _AgentReplyMembershipSnapshot:
    """Build one complete candidate without exposing partially refreshed rooms."""
    room_keys = _referenced_room_keys(signature)
    requires_current_rooms = _requires_current_room_memberships(signature)
    if not room_keys and not requires_current_rooms:
        return _AgentReplyMembershipSnapshot(policy_signature=signature, refresh_required=False)

    clients_by_user_id = {client.user_id: client for client in clients}
    joined_user_ids_by_room_id, rooms_known = await _joined_user_ids_by_room_id(clients_by_user_id)
    reusable_rooms = {(room.room_key, room.room_id): room for room in previous_rooms if room.ready}

    async def room_membership(room_key: str | None, room_id: str) -> _GrantRoomMembership:
        """Return one room's row: the previous ready one its observer still vouches for, else a fresh read."""
        joined_user_ids = joined_user_ids_by_room_id.get(room_id, [])
        previous_room = reusable_rooms.get((room_key, room_id))
        if previous_room is not None and previous_room.observer_user_id in joined_user_ids:
            return previous_room
        pinned = pinned_observers.get(room_id)
        observer_user_id = pinned if pinned in joined_user_ids else pick_observer(room_id, joined_user_ids)
        if observer_user_id is None:
            reason = "no_observer_joined" if rooms_known else "joined_rooms_unavailable"
            return _unready_room(room_key, room_id, reason=reason)
        raw_joined_user_ids = await _authoritative_room_members(
            clients_by_user_id[observer_user_id],
            room_key=room_key or room_id,
            room_id=room_id,
        )
        if raw_joined_user_ids is None:
            return _unready_room(room_key, room_id, reason="joined_members_unavailable")
        return _GrantRoomMembership(room_key, room_id, True, raw_joined_user_ids, observer_user_id)

    state = matrix_state_for_runtime(runtime_paths)
    rooms: list[_GrantRoomMembership] = []
    # Config keys that name one room share its row: one observer pick and one members read per room ID.
    rows_by_room_id: dict[str, _GrantRoomMembership] = {}
    for room_key in room_keys:
        managed_room = state.rooms.get(room_key)
        if managed_room is None:
            rooms.append(_unready_room(room_key, None, reason="managed_room_unresolved"))
            continue
        room_id = managed_room.room_id
        if room_id not in rows_by_room_id:
            rows_by_room_id[room_id] = await room_membership(room_key, room_id)
        rooms.append(replace(rows_by_room_id[room_id], room_key=room_key))
    if requires_current_rooms:
        current_room_ids = sorted(joined_user_ids_by_room_id.keys() - {room.room_id for room in rooms})
        rooms.extend([await room_membership(None, room_id) for room_id in current_room_ids])
    return _AgentReplyMembershipSnapshot(
        policy_signature=signature,
        rooms=tuple(rooms),
        refresh_required=not rooms_known or any(not room.ready for room in rooms),
        possible_joined_room_ids=frozenset(joined_user_ids_by_room_id) if rooms_known else None,
    )


async def _joined_user_ids_by_room_id(
    clients_by_user_id: dict[str, nio.AsyncClient],
) -> tuple[dict[str, list[str]], bool]:
    """Return the accounts whose own room list holds each room, and whether those lists name every joined room.

    Without an account nothing is known, and one failed list may hide the rooms only that account has joined.
    """
    answers = await asyncio.gather(*map(_authoritative_joined_room_ids, clients_by_user_id.values()))
    joined_user_ids_by_room_id: dict[str, list[str]] = {}
    for user_id, joined_room_ids in zip(clients_by_user_id, answers, strict=True):
        for room_id in joined_room_ids or ():
            joined_user_ids_by_room_id.setdefault(room_id, []).append(user_id)
    return joined_user_ids_by_room_id, bool(answers) and None not in answers


def _query_error(exc: Exception) -> str:
    """Name why a membership query raised without logging transport text, which can carry request URLs and tokens.

    nio's own refusals, such as a member lookup that raced a membership change, carry fixed text and stay readable.
    """
    if isinstance(exc, nio.LocalProtocolError):
        return f"{type(exc).__name__}: {exc}"
    return type(exc).__name__


async def _authoritative_joined_room_ids(client: nio.AsyncClient) -> frozenset[str] | None:
    """Return one observing account's joined rooms or fail closed."""
    try:
        response = await client.joined_rooms()
    except Exception as exc:
        error = _query_error(exc)
    else:
        if isinstance(response, nio.JoinedRoomsResponse):
            return frozenset(response.rooms)
        error = str(response)
    logger.warning(
        "agent_reply_observer_joined_rooms_failed",
        observer_user_id=client.user_id,
        readiness="unready",
        error=error,
    )
    return None


async def _authoritative_room_members(
    client: nio.AsyncClient,
    *,
    room_key: str,
    room_id: str,
) -> frozenset[str] | None:
    """Return raw joined Matrix user IDs for one stable room ID or fail closed."""
    try:
        response = await read_joined_members(client, room_id)
    except Exception as exc:
        error = _query_error(exc)
    else:
        if isinstance(response, nio.JoinedMembersResponse):
            return frozenset(member.user_id for member in response.members)
        error = str(response)
    logger.warning(
        "agent_reply_grant_room_snapshot_failed",
        room_key=room_key,
        room_id=room_id,
        readiness="unready",
        error=error,
    )
    return None


def _raw_membership_matches_sender(
    raw_user_ids: frozenset[str],
    sender_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> bool:
    """Match one canonical human requester against the raw Matrix membership roster."""
    return not raw_user_ids.isdisjoint(equivalent_requester_ids(sender_id, config, runtime_paths))


def _unready_room(room_key: str | None, room_id: str | None, *, reason: str) -> _GrantRoomMembership:
    """Build and log one fail-closed grant-room snapshot."""
    logger.warning(
        "agent_reply_grant_room_unready",
        room_key=room_key,
        room_id=room_id,
        readiness="unready",
        reason=reason,
    )
    return _GrantRoomMembership(room_key=room_key, room_id=room_id, ready=False)
