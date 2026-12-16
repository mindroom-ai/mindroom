"""Room membership and invite lifecycle helpers for one bot runtime."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

import nio

from mindroom.background_tasks import create_background_task
from mindroom.commands.handler import generate_welcome_message_for_room
from mindroom.constants import ROUTER_AGENT_NAME, SKIP_MENTIONS_KEY
from mindroom.contacts.federation import (
    answer_contact_invite,
    contact_member_event,
    contact_room_left,
    is_contact_invite,
    reconcile_remote_contacts,
    store_contact_invite,
)
from mindroom.contacts.flow import withdraw_removed_contact_invites
from mindroom.contacts.parties import agent_party
from mindroom.contacts.store import contact_room_ids, is_contact_room, remove_kept_contacts
from mindroom.entity_rooms import get_rooms_for_entity
from mindroom.managed_room_notice import managed_room_join_notice
from mindroom.matrix.client_delivery import DeliveredMatrixEvent, edit_message_outcome
from mindroom.matrix.client_room_admin import get_joined_rooms, names_canonical_parent
from mindroom.matrix.invited_rooms_store import (
    forget_invited_room,
    invited_rooms_path,
    is_inviter_allowed,
    load_pending_room_invites,
    pending_room_invites_path,
    read_invited_rooms,
    remember_invited_room,
    should_accept_invites,
    should_persist_invited_rooms,
    update_pending_room_invites,
)
from mindroom.matrix.mentions import format_message_with_mentions
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.rooms import is_dm_room, leave_non_dm_rooms
from mindroom.matrix.source_provenance import SYSTEM_OUTPUT
from mindroom.matrix.state import resolve_room_aliases
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.message_target import MessageTarget
from mindroom.runtime_protocols import SupportsClientConfigMemberships  # noqa: TC001
from mindroom.thread_summary.notices import send_welcome_thread_summary

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    import structlog
    from nio.durable.transport import HttpError

    from mindroom.bot import AgentBot
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.matrix.sync_continuity import SyncContinuityRecord, SyncContinuityStore
    from mindroom.matrix.users import AgentMatrixUser

__all__ = ["BotRoomLifecycle", "BotRoomLifecycleDeps"]

# An invitation whose join keeps failing stays pending for retry, so keep only
# the newest entries and inviters cannot grow the ledger without bound.
_MAX_PENDING_ROOM_INVITES = 1000

_WELCOME_HISTORY_PAGE_LIMIT = 20
_MAX_WELCOME_HISTORY_SCAN_PAGES = 10


class _SendRoomResponse(Protocol):
    """Send one room-lifecycle message to an explicit target."""

    def __call__(
        self,
        *,
        target: MessageTarget,
        response_text: str,
        skip_mentions: bool = False,
    ) -> Awaitable[str | None]:
        """Send text to the explicit Matrix target."""
        ...


class _ChangeRoomMembership(Protocol):
    """Execute one durable local membership action."""

    def __call__(
        self,
        room_id: str,
        target_membership: str,
        *,
        is_authorized: Callable[[], bool] | None = None,
        on_http_error: Callable[[HttpError], None] | None = None,
    ) -> Awaitable[bool]:
        """Join or leave through the owned ingestion gateway."""
        ...


@dataclass(frozen=True)
class BotRoomLifecycleDeps:
    """Dependencies required for room membership and invite handling."""

    agent_name: str
    agent_user: AgentMatrixUser
    runtime: SupportsClientConfigMemberships
    runtime_paths: RuntimePaths
    continuity_store: SyncContinuityStore
    get_logger: Callable[[], structlog.stdlib.BoundLogger]
    get_configured_rooms: Callable[[], Sequence[str]]
    # Exact durable ownership authorizes rejoining; cleanup exclusions may be broader.
    get_retained_room_ids: Callable[[], set[str]]
    get_cleanup_exclusions: Callable[[], Awaitable[set[str]]]
    send_response: _SendRoomResponse
    change_membership: _ChangeRoomMembership
    admit_response: Callable[[], AbstractAsyncContextManager[None]]
    # Runs the room setup that follows a configured or restored join.
    on_configured_room_joined: Callable[[str], Awaitable[None]]
    # Every successful join, configured, invited, or listed, so the bot restores the room's schedules.
    on_room_joined: Callable[[str], Awaitable[None]]
    # Publishes the entity's server state in a room it is in without a membership command.
    publish_server_state: Callable[[str], Awaitable[None]]
    get_conversation_reader: Callable[[], ConversationReader]
    # Every running agent's bot by name, which a contact request from another deployment needs to post its notice.
    get_agent_bot: Callable[[str], AgentBot | None]


@dataclass(frozen=True)
class _SentWelcome:
    """A welcome this process sent, which it edits as the room's agents change."""

    event_id: str
    text: str


def _is_welcome_history_event(event: nio.BaseEvent) -> bool:
    return isinstance(event, (nio.RoomMessage, nio.MegolmEvent)) or event.source.get("type") in (
        "m.room.message",
        "m.room.encrypted",
    )


class BotRoomLifecycle:
    """Own room joins, leaves, invite handling, and invited-room persistence."""

    deps: BotRoomLifecycleDeps
    _pending_room_invites: dict[str, str]

    def __init__(self, deps: BotRoomLifecycleDeps) -> None:
        self.deps = deps
        # The file is read wherever invited rooms are needed; reading it here makes an unreadable record fail the
        # bot's construction rather than its first room setup.
        self.invited_room_ids()
        self._pending_room_invites = load_pending_room_invites(self._pending_room_invites_file_path())
        self._invite_join_locks: dict[str, asyncio.Lock] = {}
        self._welcome_locks: dict[str, asyncio.Lock] = {}
        self._welcomed_room_ids: set[str] = set()
        self._sent_welcomes: dict[str, _SentWelcome] = {}
        self._decrypt_notice_fenced_room_ids: set[str] = set()
        self._applied_continuity_revision = -1

    def _lock_for_room(self, locks: dict[str, asyncio.Lock], room_id: str) -> asyncio.Lock:
        return locks.setdefault(room_id, asyncio.Lock())

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for room lifecycle work"
            raise RuntimeError(msg)
        return client

    def _config(self) -> Config:
        return self.deps.runtime.config

    def _logger(self) -> structlog.stdlib.BoundLogger:
        return self.deps.get_logger()

    def _should_accept_invite(self) -> bool:
        """Return whether this entity should accept one inbound room invite."""
        return should_accept_invites(self._config(), self.deps.agent_name)

    def _inviter_allowed(self, sender: str) -> bool:
        """Return whether this entity's invitation rule accepts an invitation from `sender`.

        Another deployment's contact request joins only once its owner accepts, so its inviter is never allowed here.
        """
        config, paths, name = self._config(), self.deps.runtime_paths, self.deps.agent_name
        return not is_contact_invite(config, paths, name, sender) and is_inviter_allowed(config, paths, name, sender)

    def _should_persist_invited_rooms(self) -> bool:
        """Return whether this entity persists invited room IDs across restarts."""
        return should_persist_invited_rooms(self._config(), self.deps.agent_name)

    def decrypt_notice_is_fenced(self, room_id: str) -> bool:
        """Return whether pre-join decrypt failures in this room stay silent."""
        return room_id in self._decrypt_notice_fenced_room_ids

    async def observe_trusted_sync_rooms(self, room_ids: Iterable[str]) -> None:
        """Clear join fences for rooms included in one trusted sync response."""
        record = await asyncio.to_thread(
            self.deps.continuity_store.update_join_fences,
            remove=tuple(room_ids),
        )
        self._apply_continuity_record(record)

    def _apply_continuity_record(self, record: SyncContinuityRecord) -> None:
        """Expose join fences from one already-persisted continuity update."""
        if record.revision <= self._applied_continuity_revision:
            return
        self._applied_continuity_revision = record.revision
        self._decrypt_notice_fenced_room_ids = set(record.pending_join_decrypt_fences)

    async def restore_pending_join_decrypt_fences(self) -> None:
        """Validate durable unfinished-join fences before sync can start."""
        self._apply_continuity_record(await asyncio.to_thread(self.deps.continuity_store.load))
        if not self._decrypt_notice_fenced_room_ids:
            return
        joined_rooms = await get_joined_rooms(self._client())
        if joined_rooms is None:
            self._logger().warning(
                "matrix_join_fence_restore_joined_rooms_unavailable",
                pending_join_decrypt_fence_count=len(self._decrypt_notice_fenced_room_ids),
            )
            return
        record = await asyncio.to_thread(
            self.deps.continuity_store.update_join_fences,
            retain=joined_rooms,
        )
        self._apply_continuity_record(record)

    async def _join_room_with_decrypt_notice_fence(
        self,
        room_id: str,
        *,
        on_http_error: Callable[[HttpError], None] | None = None,
    ) -> bool:
        """Fence decrypt callbacks before a live join can race its first sync."""
        await self._add_join_decrypt_notice_fence(room_id)
        return await self.deps.change_membership(room_id, "join", on_http_error=on_http_error)

    async def _add_join_decrypt_notice_fence(self, room_id: str) -> None:
        """Persist the decrypt-notice fence required before one Matrix join."""
        self._apply_continuity_record(
            await asyncio.to_thread(
                self.deps.continuity_store.update_join_fences,
                add=(room_id,),
            ),
        )

    def _client_has_joined_room(self, room_id: str) -> bool:
        """Return whether the owned client already projects this room as joined."""
        return room_id in self._client().rooms

    async def _clear_join_decrypt_notice_fence(self, room_id: str) -> None:
        """Clear a join fence after the current join work becomes terminal."""
        self._apply_continuity_record(
            await asyncio.to_thread(
                self.deps.continuity_store.update_join_fences,
                remove=(room_id,),
            ),
        )

    def _invited_rooms_file_path(self) -> Path:
        """Return the durable path for invited room IDs for this entity."""
        return invited_rooms_path(self.deps.runtime_paths, self.deps.agent_name)

    def _pending_room_invites_file_path(self) -> Path:
        """Return the durable path for outstanding invites for this entity."""
        return pending_room_invites_path(self.deps.runtime_paths, self.deps.agent_name)

    def invited_room_ids(self) -> frozenset[str]:
        """Return the rooms this entity keeps across restarts because it accepted their invites or followed their listing.

        Contact rooms are retained only by the contact lifecycle, never by an invite or room listing.
        """
        config, paths, name = self._config(), self.deps.runtime_paths, self.deps.agent_name
        invited = read_invited_rooms(paths, config, name)
        if not invited:
            return invited
        invited -= contact_room_ids(config, paths, name, any_status=True)
        try:
            return frozenset(
                room_id for room_id in invited if not is_contact_room(paths, room_id, include_unaccepted_inbound=False)
            )
        except (OSError, ValueError):
            self._logger().warning("invited_contact_room_filter_failed", exc_info=True)
            return invited

    async def _invited_room_ids_after_joined_invites(self) -> frozenset[str]:
        """Return invited rooms once every pending invite this client already joined is persisted.

        Nio removes an invitation when its durable join succeeds, so local persistence finishes before startup computes
        which rooms to join or leave.
        """
        if not self._should_persist_invited_rooms():
            return frozenset()
        for room_id, sender in self._pending_room_invites.items():
            if self._client_has_joined_room(room_id) and self._inviter_allowed(sender):
                await self._remember_invited_room(room_id)
        return await asyncio.to_thread(self.invited_room_ids)

    async def forget_invited_room(self, room_id: str) -> None:
        """Stop preserving an ad-hoc room after this bot leaves it."""
        await self._forget_pending_room_invite(room_id)
        if self._should_persist_invited_rooms():
            await asyncio.to_thread(forget_invited_room, self._invited_rooms_file_path(), room_id)
        self._welcomed_room_ids.discard(room_id)

    async def on_invite(self, room: nio.MatrixRoom, event: nio.InviteEvent) -> None:
        """Act on one invite to this account without journalling it.

        An invite has no Matrix event ID to key durable work on.
        Persist its room and inviter before network work moves to the
        background so policy changes and process restarts can reconcile it.
        """
        if (
            not isinstance(event, nio.InviteMemberEvent)
            or event.state_key != self.deps.agent_user.user_id
            or event.membership != "invite"
        ):
            return
        config, paths, name = self._config(), self.deps.runtime_paths, self.deps.agent_name
        if is_contact_invite(config, paths, name, event.sender):
            # A contact request joins only once the owner accepts, so no invite policy may join it. It is stored before
            # its handling returns, since nothing hands an invite to this handler again.
            answer = await store_contact_invite(
                config,
                paths,
                name,
                room_id=room.room_id,
                inviter=event.sender,
                reason=event.content.get("reason"),
            )
            if answer is not None:
                create_background_task(
                    answer_contact_invite(config, paths, name, self.deps.get_agent_bot, answer),
                    owner=self.deps.runtime,
                )
            return
        await self._record_pending_room_invite(room.room_id, event.sender)
        # The bot's runtime owns the handling, so its shutdown drains it.
        create_background_task(self._handle_recorded_invite(room, event.sender), owner=self.deps.runtime)

    async def on_contact_member(self, room_id: str, event: nio.RoomMemberEvent) -> None:
        """Accept, decline, or end a contact with another deployment's agent from its room's membership."""
        await contact_member_event(
            self._config(),
            self.deps.runtime_paths,
            self.deps.agent_name,
            self.deps.get_agent_bot,
            room_id=room_id,
            user_id=event.state_key,
            membership=event.membership,
        )

    async def on_contact_room_left(self, room_id: str) -> None:
        """End a contact with another deployment's agent whose room this agent is no longer in."""
        await contact_room_left(
            self._config(),
            self.deps.runtime_paths,
            self.deps.agent_name,
            self.deps.get_agent_bot,
            room_id=room_id,
        )

    async def _record_pending_room_invite(self, room_id: str, sender_id: str) -> None:
        """Persist an outstanding invite before its network work runs."""
        if self._should_persist_invited_rooms():
            await self._record_pending_room_invites({room_id: sender_id})

    async def _record_pending_room_invites(self, invites: Mapping[str, str]) -> None:
        """Merge outstanding invites into fresh durable state off the event loop."""

        def record(pending_invites: dict[str, str]) -> bool:
            changed = False
            for room_id, sender_id in invites.items():
                if pending_invites.get(room_id) != sender_id:
                    # Reinsert so the cap evicts the oldest invitations first.
                    pending_invites.pop(room_id, None)
                    pending_invites[room_id] = sender_id
                    changed = True
            for room_id in tuple(pending_invites)[: max(0, len(pending_invites) - _MAX_PENDING_ROOM_INVITES)]:
                del pending_invites[room_id]
            return changed

        self._pending_room_invites = await asyncio.to_thread(
            update_pending_room_invites,
            self._pending_room_invites_file_path(),
            record,
            "Failed to persist pending room invites",
        )

    async def _forget_pending_room_invite(self, room_id: str, *, expected_sender: str | None = None) -> None:
        """Forget a resolved outstanding invite without losing concurrent state."""

        def forget(pending_invites: dict[str, str]) -> bool:
            if room_id not in pending_invites or (
                expected_sender is not None and pending_invites[room_id] != expected_sender
            ):
                return False
            del pending_invites[room_id]
            return True

        self._pending_room_invites = await asyncio.to_thread(
            update_pending_room_invites,
            self._pending_room_invites_file_path(),
            forget,
            f"Failed to forget pending room invite {room_id}",
        )

    async def _remember_invited_room(self, room_id: str) -> None:
        """Persist one accepted invite or fail so its durable intent can retry."""
        if self._should_persist_invited_rooms():
            await asyncio.to_thread(remember_invited_room, self._invited_rooms_file_path(), room_id)

    async def _send_managed_room_notice(self, room: nio.MatrixRoom, sender: str) -> None:
        """Tell the room once that its configuration does not let this agent answer there."""
        notice = managed_room_join_notice(
            room,
            agent_name=self.deps.agent_name,
            agent_user_id=self.deps.agent_user.user_id,
            inviter=sender,
            config=self._config(),
            runtime_paths=self.deps.runtime_paths,
            membership_index=self.deps.runtime.agent_reply_memberships,
        )
        if notice is None:
            return
        target = MessageTarget.resolve(room_id=room.room_id, thread_id=None, reply_to_event_id=None, room_mode=True)
        async with self.deps.admit_response():
            event_id = await self.deps.send_response(target=target, response_text=notice, skip_mentions=True)
        if event_id is None:
            self._logger().warning("Managed room notice delivery failed", room_id=room.room_id)

    async def join_configured_rooms(self) -> tuple[set[str], set[str]]:
        """Join configured, retained and invited rooms; return the first inventory and rooms in this pass."""
        invited_rooms = await self._invited_room_ids_after_joined_invites()
        client = self._client()
        joined_rooms = await get_joined_rooms(client)
        current_rooms = set(joined_rooms or ())
        configured_and_retained = set(self.deps.get_configured_rooms()) | self.deps.get_retained_room_ids()
        invited_only = invited_rooms - configured_and_retained
        desired_rooms = sorted(configured_and_retained)
        if self._should_accept_invite():
            # A restricted invited room can require membership in a configured or retained room.
            desired_rooms.extend(sorted(invited_only))
        else:
            # An account that accepts no invite only restores saved rooms it is already in.
            for room_id in sorted(invited_only & current_rooms):
                await self.deps.publish_server_state(room_id)
                await self._room_joined(room_id)
                await self.deps.on_configured_room_joined(room_id)

        # A missing or newly joined prerequisite can make a denied room reachable on the next pass.
        can_prune = (
            joined_rooms is not None
            and not self._pending_room_invites
            and not any(self._allowed_current_inviter(room_id) is not None for room_id in tuple(client.invited_rooms))
        )
        denied_invited: list[tuple[str, HttpError]] = []
        for room_id in desired_rooms:
            if room_id in current_rooms:
                self._logger().debug("Already joined room", room_id=room_id)
                if not await self.deps.change_membership(room_id, "join"):
                    can_prune = False
                    self._logger().warning("Failed to reconcile joined room", room_id=room_id)
                    continue
            else:
                http_errors: list[HttpError] = []
                if not await self._join_room_with_decrypt_notice_fence(room_id, on_http_error=http_errors.append):
                    error = http_errors[0] if http_errors else None
                    if (
                        room_id in invited_only
                        and error is not None
                        and (error.status, error.errcode) in {(403, "M_FORBIDDEN"), (404, "M_NOT_FOUND")}
                    ):
                        denied_invited.append((room_id, error))
                    else:
                        can_prune = False
                        self._logger().warning("Failed to join room", room_id=room_id)
                    continue
                can_prune = can_prune and room_id not in invited_only
                self._logger().info("Joined room", room_id=room_id)
            await self._room_joined(room_id)
            await self.deps.on_configured_room_joined(room_id)

        for room_id, error in denied_invited:
            if not can_prune or not await self._forget_unreachable_invited_room(room_id, error):
                self._logger().warning("Failed to join room", room_id=room_id)

        # Membership of a contact room with another deployment's agent can change while no live event reaches it.
        await reconcile_remote_contacts(
            self._config(),
            self.deps.runtime_paths,
            self.deps.agent_name,
            self.deps.get_agent_bot,
        )
        return current_rooms, configured_and_retained | invited_only

    async def _forget_unreachable_invited_room(self, room_id: str, error: HttpError) -> bool:
        """Remove a stale saved room, without dropping its pending invite or racing a new join."""
        # Serialize persistence and fence cleanup with invite/listed joins, but never wait for one in progress.
        lock = self._lock_for_room(self._invite_join_locks, room_id)
        try:
            async with asyncio.timeout(0):
                await lock.acquire()
        except TimeoutError:
            return False
        try:
            if (
                room_id in self._pending_room_invites
                or room_id in self._client().invited_rooms
                or self._client_has_joined_room(room_id)
            ):
                return False
            # Leave the saved room in place if we cannot clear its fence.
            await self._clear_join_decrypt_notice_fence(room_id)
            if self._should_persist_invited_rooms():
                await asyncio.to_thread(forget_invited_room, self._invited_rooms_file_path(), room_id)
            self._welcomed_room_ids.discard(room_id)
        except OSError:
            self._logger().warning("Failed to forget unreachable invited room", room_id=room_id, exc_info=True)
            return False
        finally:
            lock.release()
        self._logger().info(
            "Forgot unreachable invited room",
            room_id=room_id,
            http_status=error.status,
            errcode=error.errcode,
        )
        return True

    async def leave_unconfigured_rooms(
        self,
        *,
        joined_at_setup: set[str] | None = None,
        handled: Iterable[str] = (),
    ) -> set[str]:
        """Leave unconfigured rooms and return those cleanup kept outside the setup pass.

        A personal agent without contacts leaves its contact rooms, so it ends those contacts in the store first.
        """
        config, name = self._config(), self.deps.agent_name
        if agent_party(config, name) is None:
            await self._end_contacts(config)
        client = self._client()
        rooms_to_leave, kept = await self._room_cleanup_plan(joined_at_setup)
        await withdraw_removed_contact_invites(client, config, self.deps.runtime_paths, name, rooms_to_leave)
        dms = await leave_non_dm_rooms(
            client,
            rooms_to_leave,
            leave_room_action=lambda room_id: self.deps.change_membership(room_id, "leave"),
        )
        return (kept | dms).difference(handled)

    async def leave_all_rooms(self, *, timeout_seconds: float) -> None:
        """Leave non-DM rooms for entity removal before sync stops, bounding durable command waits.

        A removed personal agent leaves its contact rooms too, so it ends those contacts first, as one without contacts
        does. A reload removes an entity before it publishes the config without it, so this config still names it.
        """
        client = self._client()
        config = self._config()
        try:
            joined_rooms = await get_joined_rooms(client)
            await self._end_removed_agent_contacts(client, config, joined_rooms or [])
            if joined_rooms:
                # The leave budget starts after the invitation withdrawals, so a slow one never keeps the agent joined.
                deadline = asyncio.get_running_loop().time() + timeout_seconds

                async def leave(room_id: str) -> bool:
                    try:
                        async with asyncio.timeout_at(deadline):
                            return await self.deps.change_membership(room_id, "leave")
                    except TimeoutError:
                        self._logger().warning("matrix_removal_leave_timeout", room_id=room_id)
                        return False

                await leave_non_dm_rooms(
                    client,
                    joined_rooms,
                    leave_room_action=leave,
                )
        except Exception:
            self._logger().exception("Error leaving rooms during cleanup")

    async def _end_removed_agent_contacts(self, client: nio.AsyncClient, config: Config, leaving: list[str]) -> None:
        """End a removed agent's contacts and withdraw unjoined owners' invitations to the contact rooms it is leaving.

        A contacts store that cannot be read or written is only logged, so it never keeps a removed agent in its rooms.
        """
        try:
            await self._end_contacts(config)
            if leaving:
                await withdraw_removed_contact_invites(
                    client,
                    config,
                    self.deps.runtime_paths,
                    self.deps.agent_name,
                    leaving,
                )
        except (OSError, ValueError):
            self._logger().exception("contacts_end_failed_as_agent_leaves")

    async def _end_contacts(self, config: Config) -> None:
        """Mark the contacts whose rooms a personal agent keeps removed before it leaves them, ending them for both sides."""
        name = self.deps.agent_name
        if config.personal_agent_instance(name) is None:
            return
        removed = await asyncio.to_thread(remove_kept_contacts, self.deps.runtime_paths, name)
        if removed:
            self._logger().info("contacts_removed_as_agent_leaves", contact_ids=removed)

    def _retained_contact_rooms(self, config: Config, *, include_pending_outbound: bool = True) -> frozenset[str]:
        paths, name = self.deps.runtime_paths, self.deps.agent_name
        if agent_party(config, name) is None:
            return frozenset()
        return contact_room_ids(config, paths, name, include_pending_outbound=include_pending_outbound)

    def _has_retained_room_record(self, room_id: str) -> bool:
        config, name = self._config(), self.deps.agent_name
        # The bot's setup list can still reflect the old config after an interrupted reload.
        configured = get_rooms_for_entity(name, config)
        return (
            room_id in configured
            or (bool(configured) and room_id in resolve_room_aliases(configured, self.deps.runtime_paths))
            or room_id in self.deps.get_retained_room_ids()
            or room_id in self.invited_room_ids()
            or room_id in self._retained_contact_rooms(config, include_pending_outbound=False)
        )

    async def is_room_retained(self, room_id: str) -> bool:
        """Return positive retention evidence without joining, leaving, or completing a pending invite."""
        client = self.deps.runtime.client
        if client is None:
            return False
        if self.deps.agent_name == ROUTER_AGENT_NAME:
            return True  # The owner stays in every room it joined.
        try:
            retained = await asyncio.to_thread(self._has_retained_room_record, room_id)
        except (OSError, ValueError):
            return False
        if not retained:
            retained = await is_dm_room(client, room_id) is True
        lock = self._invite_join_locks.get(room_id)
        return retained and (lock is None or not lock.locked())  # A listed join may still be validating its parent.

    async def _room_cleanup_plan(self, joined_at_setup: set[str] | None) -> tuple[list[str], set[str]]:
        """Separate possible departures before DM filtering from positively retained rooms."""
        if self.deps.agent_name == ROUTER_AGENT_NAME:
            # The owner account stays in every room it joined: it administers rooms no configuration lists.
            return [], joined_at_setup or set()
        joined_rooms = await get_joined_rooms(self._client())
        if joined_rooms is None:
            return [], set()

        current_rooms = set(joined_rooms)
        retained = set(self.deps.get_configured_rooms())
        # An active contact keeps its room while the agent has contacts, whatever the agent's invite policy says.
        retained.update(await asyncio.to_thread(self._retained_contact_rooms, self._config()))

        # An exclusion can protect an interrupted room create without confirming it. Invites have their own join path.
        protected = (
            retained | await self.deps.get_cleanup_exclusions() | await self._invited_room_ids_after_joined_invites()
        )
        kept = current_rooms & retained
        leaving, parent_ids = current_rooms - protected, current_rooms & protected
        # A room kept this way can list others in turn, so the rooms it lists are checked against it next.
        while parent_ids:
            parent_ids = {room_id for room_id in leaving if await self._keep_listed_room(room_id, parent_ids)}
            leaving -= parent_ids
            kept.update(parent_ids)
        return list(leaving), kept

    async def send_welcome_message_if_empty(self, room_id: str) -> bool:
        """Send the owner account's welcome only after confirming a configured room has no message history."""
        if room_id not in self.deps.get_configured_rooms():
            return True
        async with self._lock_for_room(self._welcome_locks, room_id):
            if room_id in self._welcomed_room_ids:
                self._logger().debug("Welcome message already handled", room_id=room_id)
                return True

            client = self._client()
            start: str | None = None
            seen_tokens: set[str] = set()
            for _ in range(_MAX_WELCOME_HISTORY_SCAN_PAGES):
                # Dendrite applies the limit before filtering and can lose the cursor on a filtered page.
                response = await client.room_messages(
                    room_id,
                    start=start,
                    direction=nio.MessageDirection.back,
                    limit=_WELCOME_HISTORY_PAGE_LIMIT,
                )
                if not isinstance(response, nio.RoomMessagesResponse):
                    self._logger().error("Failed to check room messages", room_id=room_id, error=str(response))
                    return False
                if any(_is_welcome_history_event(event) for event in response.chunk):
                    self._welcomed_room_ids.add(room_id)
                    return True
                if not response.end:
                    return await self._deliver_welcome(room_id)
                if response.end in seen_tokens:
                    self._logger().warning("Welcome history scan repeated a pagination token", room_id=room_id)
                    break
                seen_tokens.add(response.end)
                start = response.end
            else:
                self._logger().warning(
                    "Welcome history scan reached its page limit",
                    room_id=room_id,
                    max_pages=_MAX_WELCOME_HISTORY_SCAN_PAGES,
                )
            return False

    async def _deliver_welcome(self, room_id: str) -> bool:
        """Generate and deliver one welcome after its caller owns the send boundary."""
        self._logger().info("Room is empty, sending welcome message", room_id=room_id)
        welcome_msg = generate_welcome_message_for_room(room_id, self._config(), self.deps.runtime_paths)
        target = MessageTarget.resolve(
            room_id=room_id,
            thread_id=None,
            reply_to_event_id=None,
            room_mode=True,
        )
        event_id = await self.deps.send_response(
            target=target,
            response_text=welcome_msg,
            skip_mentions=True,
        )
        if event_id is None:
            self._logger().warning("Welcome message delivery failed", room_id=room_id)
            return False
        self._welcomed_room_ids.add(room_id)
        self._sent_welcomes[room_id] = _SentWelcome(event_id, welcome_msg)
        self._logger().info("Welcome message sent", room_id=room_id)
        try:
            await send_welcome_thread_summary(
                self._client(),
                room_id,
                event_id,
                self.deps.get_conversation_reader(),
                provenance=SYSTEM_OUTPUT,
            )
        except Exception:
            self._logger().exception("Welcome thread summary send failed", room_id=room_id)
        return True

    async def refresh_welcome(self, room_id: str) -> None:
        """Edit the welcome this process sent in a room to list the agents there now, such as ones that joined after it.

        It waits for an access reload, as any visible send does.
        A welcome sent before a restart stays as it was, as does one in a room the config no longer names.
        """
        async with self.deps.admit_response(), self._lock_for_room(self._welcome_locks, room_id):
            sent = self._sent_welcomes.get(room_id)
            if sent is None or room_id not in self.deps.get_configured_rooms():
                return
            text = generate_welcome_message_for_room(room_id, self._config(), self.deps.runtime_paths)
            if text == sent.text:
                return
            content = format_message_with_mentions(
                self._config(),
                self.deps.runtime_paths,
                text,
                extra_content={SKIP_MENTIONS_KEY: True},
            )
            outcome = await edit_message_outcome(
                self._client(),
                room_id,
                sent.event_id,
                content,
                text,
                provenance=UNRESTRICTED_OUTPUT,
            )
            if not isinstance(outcome, DeliveredMatrixEvent):
                self._logger().warning("Welcome message edit failed", room_id=room_id, error=str(outcome))
                return
            self._sent_welcomes[room_id] = replace(sent, text=text)

    async def reconcile_pending_invites(self) -> None:
        """Re-evaluate durable and cached invites after configuration changes.

        Each room is handled on its own, so one whose join keeps failing is
        logged and stays pending without stopping the rest of the pass.
        """
        client = self._client()
        await self._record_pending_room_invites(
            {
                room.room_id: room.inviter
                for room in tuple(client.invited_rooms.values())
                if room.inviter is not None and self._inviter_allowed(room.inviter)
            },
        )
        for room_id, sender in tuple(self._pending_room_invites.items()):
            room = client.invited_rooms.get(room_id)
            if room is None:
                room = nio.MatrixInvitedRoom(room_id, self.deps.agent_user.user_id)
                room.inviter = sender
            try:
                await self._handle_recorded_invite(room, sender)
            except Exception:
                self._logger().exception("Pending invite reconciliation failed", room_id=room_id, sender=sender)

    def _allowed_current_inviter(self, room_id: str) -> str | None:
        """Return the current Matrix inviter when the latest policy allows it."""
        current_invite = self._client().invited_rooms.get(room_id)
        if current_invite is None or current_invite.inviter is None:
            return None
        sender = current_invite.inviter
        return sender if self._inviter_allowed(sender) else None

    async def _handle_recorded_invite(self, room: nio.MatrixRoom, sender: str) -> None:
        """Accept one recorded invite when its dedicated invitation policy allows it."""
        async with self._lock_for_room(self._invite_join_locks, room.room_id):
            if not self._should_accept_invite():
                self._logger().info("Ignored invite", room_id=room.room_id, sender=sender)
                return
            joined = self._client_has_joined_room(room.room_id)
            if not joined and await self._is_contact_room(room.room_id):
                # Joining a contact's room is the acceptance the other side reads, so only accepting it may join,
                # whatever the current config says of its inviter.
                self._logger().info("ignoring_invite_to_contact_room", room_id=room.room_id, sender=sender)
                await self._forget_pending_room_invite(room.room_id, expected_sender=sender)
                return
            allowed_sender = (
                self._pending_room_invites.get(room.room_id) if joined else self._allowed_current_inviter(room.room_id)
            )
            if joined and allowed_sender is not None and not self._inviter_allowed(allowed_sender):
                allowed_sender = None
            if allowed_sender is None:
                self._logger().debug(
                    "ignoring_invite_from_disallowed_sender",
                    user_id=sender,
                    room_id=room.room_id,
                )
                if not joined:
                    # A refused or withdrawn invitation can never be joined, and
                    # keeping its entry would only let inviters grow the ledger.
                    await self._forget_pending_room_invite(room.room_id, expected_sender=sender)
                return
            sender = allowed_sender

            if not joined and not await self._join_current_invitation(room.room_id, sender):
                # The invitation was withdrawn or replaced before the join; a
                # replacement keeps its own entry for its own handler.
                await self._forget_pending_room_invite(room.room_id, expected_sender=sender)
                return

            self._logger().info("Joined room", room_id=room.room_id)
            await self._remember_invited_room(room.room_id)
            if not joined:
                await self._send_managed_room_notice(room, sender)
            await self._room_joined(room.room_id)
            await self._forget_pending_room_invite(room.room_id, expected_sender=sender)

    async def _is_contact_room(self, room_id: str) -> bool:
        """Return whether contact handling owns this bot's use of the room, or cannot be ruled out."""
        config, paths, name = self._config(), self.deps.runtime_paths, self.deps.agent_name
        try:
            if room_id in await asyncio.to_thread(contact_room_ids, config, paths, name, any_status=True):
                return True
            return await asyncio.to_thread(is_contact_room, paths, room_id, include_unaccepted_inbound=False)
        except (OSError, ValueError):
            self._logger().warning("contact_room_invite_check_failed", room_id=room_id, exc_info=True)
            return True

    async def _join_current_invitation(self, room_id: str, sender: str) -> bool:
        """Authorize a new join at the point Nio takes command ownership."""
        self._logger().info("Received invite", room_id=room_id, sender=sender)
        await self._add_join_decrypt_notice_fence(room_id)

        def invite_is_current() -> bool:
            return self._allowed_current_inviter(room_id) == sender

        if await self.deps.change_membership(room_id, "join", is_authorized=invite_is_current):
            return True
        if not invite_is_current():
            await self._clear_join_decrypt_notice_fence(room_id)
            return False
        # False covers HTTP failures (logged by change_local_membership), stale positions,
        # and lost room readiness; none proves a terminal rejection of this invitation.
        self._logger().error("Failed to join room", room_id=room_id)
        msg = f"Failed to join invited room {room_id}"
        raise RuntimeError(msg)

    async def _room_joined(self, room_id: str) -> None:
        """Restore after the configured, invite or canonical-listing admission; then follow the room's listings."""
        await self.deps.on_room_joined(room_id)
        self._follow_listed_rooms(room_id)

    async def on_space_child(self, room: nio.MatrixRoom, event: nio.RoomSpaceChildEvent) -> None:
        """Follow the rooms a room this bot is in lists under it, or leave one that room took off its list.

        The event only starts the work, in the background because joining waits for this bot's own sync, and the rooms'
        current state decides it, so a replayed or superseded event changes nothing.
        """
        if event.source["content"].get("via"):
            self._follow_listed_rooms(room.room_id)
            return
        if self.deps.agent_name == ROUTER_AGENT_NAME:
            return  # The owner account stays in every room it joined.
        create_background_task(
            self._leave_unlisted_room(room.room_id, event.state_key),
            name=f"unlisted_room_leave_{self.deps.agent_name}",
            owner=self.deps.runtime,
        )

    def _follow_listed_rooms(self, parent_id: str) -> None:
        """Join, in the background, the rooms a room this bot is in lists under it.

        The room is read only when its synced list names a room this bot is not in.
        """
        rooms = self._client().rooms
        if parent_id not in rooms or not rooms[parent_id].children - rooms.keys():
            return
        create_background_task(
            self._join_listed_rooms(parent_id),
            name=f"listed_rooms_join_{self.deps.agent_name}",
            owner=self.deps.runtime,
        )

    async def _admitted_listed_rooms(self, parent_id: str) -> list[str]:
        """Return the rooms a room lists whose listing this bot's invitation rule would accept from whoever listed it."""
        if not self._should_accept_invite():
            return []
        listed = await _listed_rooms(self._client(), parent_id) or {}
        return [room_id for room_id, lister in listed.items() if self._inviter_allowed(lister)]

    async def _join_listed_rooms(self, parent_id: str) -> None:
        """Join each room a room lists that this bot would follow."""
        for room_id in await self._admitted_listed_rooms(parent_id):
            await self._join_listed_room(parent_id, room_id)

    async def _join_listed_room(self, parent_id: str, room_id: str) -> None:
        """Join one listed room, keeping it only when it names the room that lists it as its canonical parent."""
        async with self._lock_for_room(self._invite_join_locks, room_id):
            parent = self._client().rooms.get(parent_id)
            # The synced list decides, so a removal handled since the listing was read keeps the bot out.
            if self._client_has_joined_room(room_id) or parent is None or room_id not in parent.children:
                return
            if await self._is_contact_room(room_id):
                return
            # Kept as an accepted invitation is, and before the join, so a cleanup pass meanwhile never leaves it.
            await self._remember_invited_room(room_id)
            joined = await self._join_room_with_decrypt_notice_fence(room_id)
            if joined and await names_canonical_parent(self._client(), room_id, parent_id):
                self._logger().info("Joined listed room", room_id=room_id, parent_id=parent_id)
                await self._room_joined(room_id)
                return
            await self.forget_invited_room(room_id)
            if joined:
                # Listed, but not a room under the one listing it.
                await self.deps.change_membership(room_id, "leave")
            else:
                self._logger().warning("Failed to join listed room", room_id=room_id, parent_id=parent_id)

    async def _keep_listed_room(self, room_id: str, parent_ids: set[str]) -> bool:
        """Keep a joined room as followed when one of `parent_ids` lists it as this bot would follow it.

        A room another task is handling or waiting for is not kept, so a cleanup never waits on work that a config
        reload holds back.
        """
        lock = self._lock_for_room(self._invite_join_locks, room_id)
        try:
            async with asyncio.timeout(0):
                await lock.acquire()
        except TimeoutError:
            return False
        try:
            if await self._is_contact_room(room_id):
                return False
            client = self._client()
            for parent_id in parent_ids:
                parent = client.rooms.get(parent_id)
                if (
                    parent is not None
                    and room_id in parent.children
                    and room_id in await self._admitted_listed_rooms(parent_id)
                    and await names_canonical_parent(client, room_id, parent_id)
                ):
                    self._logger().info(
                        "Keeping listed room taken out of the configuration",
                        room_id=room_id,
                        parent_id=parent_id,
                    )
                    await self._remember_invited_room(room_id)
                    return True
            return False
        finally:
            lock.release()

    async def _leave_unlisted_room(self, parent_id: str, room_id: str) -> None:
        """Leave a room its canonical parent no longer lists; a Space's rooms, and any doubt, keep this bot in.

        A room configured for this bot, or its personal room, stays too.
        """
        async with self._lock_for_room(self._invite_join_locks, room_id):
            kept = {*self.deps.get_configured_rooms(), *self.deps.get_retained_room_ids()}
            if not self._client_has_joined_room(room_id) or room_id in kept:
                return
            client = self._client()
            listed = await _listed_rooms(client, parent_id)
            if listed is None or room_id in listed or not await names_canonical_parent(client, room_id, parent_id):
                return
            self._logger().info("Leaving room taken off its parent's list", room_id=room_id, parent_id=parent_id)
            await self.deps.change_membership(room_id, "leave")


async def _listed_rooms(client: nio.AsyncClient, room_id: str) -> dict[str, str] | None:
    """Return each room ID one room lists under it with `m.space.child`, mapped to whoever listed it.

    A Space's rooms are its own, so a Space, like a room whose state cannot be read, returns None.
    """
    response = await read_filtered_room_state(client, room_id, ("m.room.create", "m.space.child"))
    if not isinstance(response, nio.RoomGetStateResponse):
        return None
    listed: dict[str, str] = {}
    for event in response.events:
        if event["type"] == "m.room.create" and event["content"].get("type") == "m.space":
            return None
        if event["type"] == "m.space.child" and event["state_key"].startswith("!") and event["content"].get("via"):
            listed[event["state_key"]] = event["sender"]
    return listed
