"""Recoverable personal rooms owned by an existing agent's Matrix runtime."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import nio

from mindroom.authorization import ReplyMembershipPendingError, is_sender_allowed_for_agent_reply_in_room
from mindroom.background_tasks import create_background_task, run_blocking_until_complete
from mindroom.constants import (
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    SOURCE_KIND_KEY,
    resolve_config_relative_path,
)
from mindroom.dispatch_source import HOOK_DISPATCH_SOURCE_KIND
from mindroom.entity_resolution import (
    persisted_owner_matrix_id,
    prepared_entity_names_by_user_id,
)
from mindroom.file_locks import async_exclusive_file_lock
from mindroom.logging_config import get_logger
from mindroom.managed_room_notice import join_names
from mindroom.matrix.avatar import set_room_avatar_from_file
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.client_room_admin import (
    add_room_to_space,
    admin_join_room_user_failure,
    create_room,
    ensure_managed_room_power_levels,
    ensure_room_admin_power_levels,
    get_room_members,
    invite_to_room,
)
from mindroom.matrix.client_session import single_attempt_transport
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.personal_room_store import (
    PERSONAL_ROOM_OWNERSHIP_EVENT,
    PersonalRoomRecord,
    personal_room_create_lock,
    personal_room_digest,
    personal_room_ownership,
    personal_room_record_path,
    read_personal_room,
    write_personal_room,
)
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.room_power import privileged_creators, user_power_level
from mindroom.matrix.state import matrix_state_for_runtime, resolve_room_aliases
from mindroom.matrix.state_failures import StateFailure, state_failure
from mindroom.matrix_filtered_state import read_filtered_room_state
from mindroom.matrix_identifiers import managed_room_alias
from mindroom.requester_identity import (
    is_human_requester_id,
    is_managed_entity_id,
    resolve_human_requester_alias,
    runtime_matrix_domain,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from pathlib import Path

    from mindroom.config.personal_rooms import PersonalRoomsConfig
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_protocols import SupportsClientConfigMemberships

__all__ = [
    "PersonalRoomLinkError",
    "PersonalRoomMembershipPendingError",
    "PersonalRoomRosterMismatchError",
    "PersonalRoomService",
    "PersonalRoomValidationError",
    "is_onboarding_room_member",
]

logger = get_logger(__name__)

_GUEST_REMOVAL_REASON = "Personal rooms are private to their owner"
_GUEST_REMOVAL_NOTICE = (
    "This room is private to {owner}, so I removed {guests}. To work with other people, use a shared room."
)
# Only imported rooms remove agents: a room MindRoom created hides history from before an invite.
_AGENT_REMOVAL_REASON = (
    "This room existed before it became a personal room, so only the agents its personal-room record lists can stay"
)
_AGENT_REMOVAL_NOTICE = (
    "I removed {agents} because this room existed before it became a personal room, "
    "and only the agents its personal-room record lists can stay here. "
    "Inviting {pronoun} here again will remove {pronoun} again."
)
_AGENT_REMOVAL_ADVICE = " To talk to {agents}, create a new room and invite {pronoun}."
# Retries for a removal a member event could not finish. After the last one,
# the next member event in the room or a restart reconciliation of an eligible
# owner tries again.
_GUEST_REMOVAL_RETRY_SECONDS = (30.0, 120.0, 600.0)
_UNREADABLE_ROOM_ERRCODES = frozenset({"M_FORBIDDEN", "M_NOT_FOUND"})
# A homeserver that accepts invites itself joins the owner about 100 ms after the invite; Tuwunel retries a failed
# acceptance after 1 s, so this covers its first attempt and one retry.
_OWNER_JOIN_WAIT_SECONDS = 2.0
_OWNER_JOIN_POLL_SECONDS = 0.1


def _pronoun(names: list[str]) -> str:
    """Return the pronoun for one named agent or several."""
    return "it" if len(names) == 1 else "them"


async def is_onboarding_room_member(source_client: nio.AsyncClient, user_id: str, source_room_id: str) -> bool:
    """Return whether a requester is still in the onboarding room that admits them; raise when its members are unknown."""
    members = await get_room_members(source_client, source_room_id)
    if members is None:
        msg = "Personal-room onboarding membership unavailable"
        raise RuntimeError(msg)
    return user_id in members


class _PolicyChangedError(Exception):
    """Current policy no longer authorizes this provisioning attempt."""


class PersonalRoomMembershipPendingError(ReplyMembershipPendingError):
    """A personal-room authorization check is waiting for authoritative membership."""

    def __init__(self, room_id: str, resolved: Callable[[], bool]) -> None:
        super().__init__()
        self.room_id = room_id
        self.resolved = resolved


class PersonalRoomLinkError(RuntimeError):
    """The room needs another Space linking attempt, but onboarding is complete."""


class PersonalRoomValidationError(RuntimeError):
    """A personal room fails an ownership check that no retry passes until someone repairs the room or its alias."""


class PersonalRoomRosterMismatchError(PersonalRoomValidationError):
    """An imported room holds people outside its attested roster until someone removes them."""

    def __init__(self, room_id: str, unexpected_user_ids: Iterable[str]) -> None:
        super().__init__("Personal-room ownership or membership does not match")
        self.room_id = room_id
        self.unexpected_user_ids = tuple(sorted(unexpected_user_ids))


class _PersonalRoomWelcomeDeviceError(PersonalRoomValidationError):
    """A pending welcome belongs to a Matrix device this agent no longer uses, so no retry may send it.

    The welcome's transaction ID deduplicates only on its device, and the runtime never logs in to an earlier device
    again, so only restoring that device's credentials and store would let it go out.
    """


@dataclass
class PersonalRoomService:
    """Keep only personal-room lifecycle state; execution remains in the normal bot."""

    agent_name: str
    runtime: SupportsClientConfigMemberships
    runtime_paths: RuntimePaths
    change_membership: Callable[[str, str], Awaitable[bool]]
    _guest_removal_retries: dict[str, asyncio.Task[None]] = field(default_factory=dict, init=False, repr=False)

    def _settings(self) -> PersonalRoomsConfig | None:
        """Return the settings this agent serves, directly or as one user's agent from the named template."""
        return self.runtime.config.personal_room_settings_for(self.agent_name)

    def _client(self) -> nio.AsyncClient:
        client = self.runtime.client
        if client is None:
            msg = "Personal-room agent is not connected"
            raise RuntimeError(msg)
        return client

    def _allowed(self, user_id: str, room_id: str, source_client: nio.AsyncClient | None = None) -> bool:
        try:
            return self._reply_allowed(user_id, room_id, source_client)
        except ReplyMembershipPendingError:
            resolved = partial(self._reply_membership_resolved, user_id, room_id, source_client)
            raise PersonalRoomMembershipPendingError(room_id, resolved) from None

    def _reply_membership_resolved(self, user_id: str, room_id: str, source_client: nio.AsyncClient | None) -> bool:
        """Wake whether the grant now allows or denies; let the retry handle any other error."""
        try:
            self._reply_allowed(user_id, room_id, source_client)
        except ReplyMembershipPendingError:
            return False
        except Exception:
            return True  # Let ordinary reconciliation report the error.
        return True

    def _reply_allowed(self, user_id: str, room_id: str, source_client: nio.AsyncClient | None) -> bool:
        config = self.runtime.config
        return is_human_requester_id(user_id, config, self.runtime_paths) and is_sender_allowed_for_agent_reply_in_room(
            user_id,
            self.agent_name,
            config,
            room_id,
            self.runtime_paths,
            self.runtime.agent_reply_memberships,
            require_resolved_membership=True,
            observed_room=None if source_client is None else source_client.rooms.get(room_id),
        )

    def _current_settings(
        self,
        user_id: str,
        source_room_id: str,
        source_client: nio.AsyncClient | None = None,
    ) -> PersonalRoomsConfig | None:
        """Read current onboarding and access policy at an authority boundary; a user's own agent serves only them."""
        settings = self._settings()
        config = self.runtime.config
        instance = config.personal_agent_instance(self.agent_name)
        if (
            settings is None
            or (
                instance is not None
                and resolve_human_requester_alias(user_id, config, self.runtime_paths) != instance.user_id
            )
            or source_room_id not in resolve_room_aliases(settings.onboarding_rooms, self.runtime_paths)
            or not self._allowed(user_id, source_room_id, source_client)
        ):
            return None
        return settings

    def _require_current_settings(self, user_id: str, source_room_id: str) -> PersonalRoomsConfig:
        settings = self._current_settings(user_id, source_room_id)
        if settings is None:
            raise _PolicyChangedError
        return settings

    def _requester_admin_allowed(self, record: PersonalRoomRecord, source_room_id: str) -> bool:
        settings = self._current_settings(record.user_id, source_room_id)
        return settings is not None and settings.requester_admin

    def _avatar_write_allowed(
        self,
        record: PersonalRoomRecord,
        source_room_id: str,
        choice: tuple[str | None, bool],
    ) -> bool:
        settings = self._current_settings(record.user_id, source_room_id)
        return settings is not None and (settings.avatar, settings.avatar_from_requester) == choice

    def _welcome_write_allowed(self, record: PersonalRoomRecord, source_room_id: str, *, human_joined: bool) -> bool:
        if self._current_settings(record.user_id, source_room_id) is None:
            return False
        assert record.room_id is not None
        assert record.welcome_content is not None
        dispatch = record.welcome_content.get(SOURCE_KIND_KEY) == HOOK_DISPATCH_SOURCE_KIND
        return not dispatch or (human_joined and self._allowed(record.user_id, record.room_id))

    async def _eligible_settings(
        self,
        user_id: str,
        source_room_id: str,
        source_client: nio.AsyncClient,
    ) -> PersonalRoomsConfig | None:
        # The source's sync can defer denial while the grant observer catches up, but never grants access.
        if self._current_settings(user_id, source_room_id, source_client) is None:
            return None
        if not await is_onboarding_room_member(source_client, user_id, source_room_id):
            return None
        return self._current_settings(user_id, source_room_id)

    async def ensure(
        self,
        user_id: str,
        source_room_id: str,
        source_client: nio.AsyncClient,
        *,
        reinvite_departed_owner: bool = False,
        poster: Callable[[tuple[str | None, str] | None], nio.AsyncClient | None] | None = None,
        admin: nio.AsyncClient | None = None,
    ) -> str | None:
        """Reconcile a currently eligible human from a room its steward observed through ``source_client``.

        ``poster`` sends the confirmation, and ``admin`` handles the optional admin join and root Space link.
        The observing account can confirm or admin-join, but only the owner account can link the room.
        """
        if await self._eligible_settings(user_id, source_room_id, source_client) is None:
            return None
        path = personal_room_record_path(self.runtime_paths, self.agent_name, user_id)
        with suppress(_PolicyChangedError):
            async with async_exclusive_file_lock(path.with_suffix(".lock")):
                settings = await self._eligible_settings(user_id, source_room_id, source_client)
                if settings is None:
                    return None
                record = await run_blocking_until_complete(read_personal_room, path)
                if record is None:
                    record = PersonalRoomRecord(
                        user_id=user_id,
                        alias=managed_room_alias(
                            f"{settings.alias_prefix}_{personal_room_digest(user_id)[:20]}",
                            runtime_matrix_domain(self.runtime_paths),
                            self.runtime_paths,
                        ),
                        source_room_id=source_room_id,
                    )
                    await run_blocking_until_complete(write_personal_room, path, record)
                if (record.resume_source_room_id or record.source_room_id) != source_room_id:
                    self._require_current_settings(user_id, source_room_id)
                    record.resume_source_room_id = source_room_id
                    await run_blocking_until_complete(write_personal_room, path, record)
                if record.room_id is None:
                    async with personal_room_create_lock(path):
                        record.room_id = await self._resolve_or_create(record, source_room_id)
                        await run_blocking_until_complete(write_personal_room, path, record)
                human_joined = await self._reconcile_membership(
                    record,
                    path,
                    admin or source_client,
                    source_room_id,
                    reinvite_departed_owner,
                )
                # Keep the validated room's MindRoom state power levels current. The room's steward publishes its
                # thread mode and accounts, as in any room.
                await ensure_managed_room_power_levels(self._client(), record.room_id)
                if human_joined is None:
                    return record.room_id
                try:
                    await self._finish(record, path, source_room_id, human_joined=human_joined)
                    settings = self._require_current_settings(user_id, source_room_id)
                    if source_room_id == record.source_room_id:
                        await self._confirm(record, path, settings, poster or (lambda _sender: source_client))
                except Exception:
                    # A notice error must not block publication or be replaced by a link error.
                    with suppress(Exception):
                        await self._link_root_space(record, source_room_id, admin)
                    raise
                if not await self._link_root_space(record, source_room_id, admin):
                    msg = "Personal-room root Space link failed"
                    raise PersonalRoomLinkError(msg)
                return record.room_id
        return None

    async def _link_root_space(
        self,
        record: PersonalRoomRecord,
        source_room_id: str,
        admin: nio.AsyncClient | None,
    ) -> bool:
        def write_allowed() -> bool:
            config = self.runtime.config
            space = config.matrix_space
            return (
                space.enabled
                and space.include_personal_rooms
                and self._current_settings(record.user_id, source_room_id) is not None
                and record.room_id not in resolve_room_aliases(list(config.managed_room_keys()), self.runtime_paths)
            )

        if admin is None:
            return True
        assert record.room_id is not None
        space_id = None
        try:
            if not write_allowed() or not (space_id := matrix_state_for_runtime(self.runtime_paths).space_room_id):
                return True
            with single_attempt_transport():
                if await add_room_to_space(
                    admin,
                    space_id,
                    record.room_id,
                    runtime_matrix_domain(self.runtime_paths),
                    personal_room=True,
                    write_allowed=write_allowed,
                ):
                    return True
        except Exception:
            logger.warning("Failed to link personal room under root Space", room_id=record.room_id, exc_info=True)
        return space_id is None or not write_allowed()

    async def _reconcile_membership(
        self,
        record: PersonalRoomRecord,
        path: Path,
        source_client: nio.AsyncClient,
        source_room_id: str,
        reinvite_departed_owner: bool,
    ) -> bool | None:
        """Refresh remote authority at each requester mutation; None preserves a departure."""
        roster = await self._validate_room(record)
        initial_owner_membership = roster.get(record.user_id)
        allow_reinvite = initial_owner_membership == "leave" and reinvite_departed_owner and record.adoption is None
        if await self._observe_owner_membership(record, path, initial_owner_membership, allow_reinvite):
            return None
        self._require_current_settings(record.user_id, source_room_id)
        assert record.room_id is not None
        if not await self.change_membership(record.room_id, "join"):
            msg = "Personal-room agent membership failed"
            raise RuntimeError(msg)
        roster = await self._validate_room(record)
        owner_membership = roster.get(record.user_id)
        if await self._observe_owner_membership(record, path, owner_membership, allow_reinvite):
            return None
        await self._invite_owner_if_needed(record, owner_membership, source_room_id)
        roster = await self._validate_room(record)
        owner_membership = roster.get(record.user_id)
        if await self._observe_owner_membership(record, path, owner_membership, False):
            return None
        return await self._finish_initial_join(
            record,
            path,
            source_client,
            source_room_id,
            initial_owner_membership,
            owner_membership,
        )

    async def _invite_owner_if_needed(
        self,
        record: PersonalRoomRecord,
        owner_membership: str | None,
        source_room_id: str,
    ) -> None:
        """Invite only an absent owner or one with explicit re-invite authority."""
        if owner_membership in {"join", "invite"}:
            return
        self._require_current_settings(record.user_id, source_room_id)
        assert record.room_id is not None
        if not await invite_to_room(self._client(), record.room_id, record.user_id):
            msg = "Personal-room invite failed"
            raise RuntimeError(msg)

    async def _observe_owner_membership(
        self,
        record: PersonalRoomRecord,
        path: Path,
        owner_membership: str | None,
        reinvite_departed_owner: bool,
    ) -> bool:
        """Retire initial join intent on observed completion or departure before further work."""
        if record.initial_join_pending and owner_membership in {"join", "leave", "ban"}:
            record.initial_join_pending = False
            await run_blocking_until_complete(write_personal_room, path, record)
        if owner_membership not in {"leave", "ban"}:
            return False
        return owner_membership == "ban" or record.adoption is not None or not reinvite_departed_owner

    async def _finish_initial_join(
        self,
        record: PersonalRoomRecord,
        path: Path,
        source_client: nio.AsyncClient,
        source_room_id: str,
        initial_owner_membership: str | None,
        current_owner_membership: str | None,
    ) -> bool:
        """Retry only an initial create's join while the original roster permits it."""
        if not record.initial_join_pending:
            return current_owner_membership == "join"
        settings = self._require_current_settings(record.user_id, source_room_id)
        if (
            initial_owner_membership in {None, "invite"}
            and current_owner_membership == "invite"
            and settings.auto_join_requester
        ):
            assert record.room_id is not None
            failure = await admin_join_room_user_failure(source_client, record.room_id, record.user_id)
            # A homeserver that accepts invites itself may join the owner just after this attempt's invite.
            invited_now = initial_owner_membership is None
            if failure is not None and not (invited_now and await self._owner_joins_within_wait(record)):
                msg = f"Personal-room initial join failed: the admin join {failure}"
                raise RuntimeError(msg)
            human_joined = True
        else:
            human_joined = current_owner_membership == "join"
        record.initial_join_pending = False
        await run_blocking_until_complete(write_personal_room, path, record)
        return human_joined

    async def _owner_joins_within_wait(self, record: PersonalRoomRecord) -> bool:
        """Return whether the owner's membership becomes `join` within a short wait, slow reads included."""
        assert record.room_id is not None
        try:
            async with asyncio.timeout(_OWNER_JOIN_WAIT_SECONDS):
                while True:
                    response = await self._client().room_get_state_event(
                        record.room_id,
                        "m.room.member",
                        record.user_id,
                    )
                    if (
                        isinstance(response, nio.RoomGetStateEventResponse)
                        and response.content.get("membership") == "join"
                    ):
                        return True
                    await asyncio.sleep(_OWNER_JOIN_POLL_SECONDS)
        except TimeoutError:
            return False

    async def _resolve_or_create(self, record: PersonalRoomRecord, source_room_id: str) -> str:
        client = self._client()
        response = await client.room_resolve_alias(record.alias)
        if isinstance(response, nio.RoomResolveAliasResponse):
            return await self._adopt_aliased_room(record, response.room_id)
        if not isinstance(response, nio.RoomResolveAliasError) or response.status_code != "M_NOT_FOUND":
            msg = "Personal-room alias lookup failed"
            raise RuntimeError(msg)
        settings = self._require_current_settings(record.user_id, source_room_id)
        values = self._template_values(record)
        room_id = await create_room(
            client,
            name=settings.name.format(**values),
            alias=record.alias[1:].split(":", 1)[0],
            topic=settings.topic.format(**values),
            initial_state=[
                {
                    "type": PERSONAL_ROOM_OWNERSHIP_EVENT,
                    "state_key": "",
                    "content": personal_room_ownership(record.user_id, client.user_id),
                },
                {"type": "m.room.join_rules", "state_key": "", "content": {"join_rule": "invite"}},
                {"type": "m.room.history_visibility", "state_key": "", "content": {"history_visibility": "invited"}},
            ],
        )
        if room_id is not None:
            record.initial_join_pending = settings.auto_join_requester
            return room_id
        # Concurrent creators and ambiguous create responses converge on the alias.
        response = await client.room_resolve_alias(record.alias)
        if isinstance(response, nio.RoomResolveAliasResponse):
            return await self._adopt_aliased_room(record, response.room_id)
        msg = "Personal-room creation failed"
        raise RuntimeError(msg)

    async def _adopt_aliased_room(self, record: PersonalRoomRecord, room_id: str) -> str:
        """Reuse the room the personal alias names only if this agent owns it."""
        record.room_id = room_id
        try:
            await self._validate_room(record)
        except PersonalRoomValidationError as error:
            # Any local account can bind the deterministic alias first.
            msg = f"Personal-room alias {record.alias} names room {room_id}, which this agent does not own"
            raise PersonalRoomValidationError(msg) from error
        return room_id

    async def _validate_room(self, record: PersonalRoomRecord) -> dict[str, str]:
        assert record.room_id is not None
        response = await read_filtered_room_state(
            self._client(),
            record.room_id,
            (
                "m.room.create",
                PERSONAL_ROOM_OWNERSHIP_EVENT,
                "m.room.member",
                "m.room.power_levels",
                "m.room.join_rules",
                "m.room.history_visibility",
            ),
        )
        if not isinstance(response, nio.RoomGetStateResponse):
            # A room this agent cannot read, such as one another account bound
            # to the alias, stays unreadable; other failures are transient.
            hidden = isinstance(response, nio.RoomGetStateError) and response.status_code in _UNREADABLE_ROOM_ERRCODES
            msg = "Personal-room ownership state unavailable"
            raise (PersonalRoomValidationError if hidden else RuntimeError)(msg)
        visibility = await self._client().room_get_visibility(record.room_id)
        if not isinstance(visibility, nio.RoomGetVisibilityResponse) or visibility.visibility != "private":
            public = isinstance(visibility, nio.RoomGetVisibilityResponse)
            msg = "Personal-room directory must remain private"
            raise (PersonalRoomValidationError if public else RuntimeError)(msg)
        state = {(event["type"], event.get("state_key", "")): event for event in response.events}
        creator = state.get(("m.room.create", ""), {}).get("sender")
        marker = state.get((PERSONAL_ROOM_OWNERSHIP_EVENT, ""), {})
        roster = {
            key: event.get("content", {}).get("membership", "")
            for (kind, key), event in state.items()
            if kind == "m.room.member"
        }
        joined_or_invited = {
            user_id for user_id, membership in roster.items() if membership in {"join", "invite", "knock"}
        }
        agent_id = self._client().user_id
        expected_creator = agent_id
        expected_history = "invited"
        permitted_members = {record.user_id, agent_id}
        if record.adoption is None:
            # The owner may bring in any MindRoom agent: history visibility keeps
            # what came before its invite hidden, and agent access rules still
            # apply. An imported room may share its history, so an agent outside
            # its attested roster is removed instead.
            permitted_members.update(filter(self._is_agent, joined_or_invited))
        else:
            expected_creator = record.adoption.creator_user_id
            expected_history = record.adoption.expected_history_visibility
            permitted_members.update(record.adoption.additional_user_ids)
            router_id = record.adoption.router_user_id
            if record.adoption.agent_user_id != agent_id or (
                router_id is not None and router_id != persisted_owner_matrix_id(self.runtime_paths)
            ):
                msg = "Personal-room adopted ownership identity does not match"
                raise PersonalRoomValidationError(msg)
            if router_id is not None:
                permitted_members.add(router_id)
        power = state.get(("m.room.power_levels", ""), {}).get("content", {})
        # Room version 12 never lists the creating agent, whose power is unlimited.
        creators = privileged_creators(state.get(("m.room.create", ""), {}))
        agent_power = user_power_level(power, agent_id, creators)
        if (
            creator != expected_creator
            or marker.get("sender") != self._client().user_id
            or marker.get("content") != personal_room_ownership(record.user_id, agent_id)
            or roster.get(self._client().user_id) != "join"
            or agent_power < max(100, power.get("state_default", 50), power.get("invite", 0))
            or state.get(("m.room.join_rules", ""), {}).get("content", {}).get("join_rule") != "invite"
            or state.get(("m.room.history_visibility", ""), {}).get("content", {}).get("history_visibility")
            != expected_history
        ):
            msg = "Personal-room ownership or membership does not match"
            raise PersonalRoomValidationError(msg)
        guests = joined_or_invited - permitted_members
        if guests:
            # An imported room holding a person outside its attested roster
            # fails closed instead; only MindRoom's own agents are removed from it.
            if record.adoption is not None and not all(map(self._is_agent, guests)):
                raise PersonalRoomRosterMismatchError(record.room_id, guests)
            await self._remove_guests(record, guests, state)
            roster.update(dict.fromkeys(guests, "leave"))
        return roster

    def _is_agent(self, user_id: str) -> bool:
        """Return whether one member is a configured router, agent, or team account.

        Not the internal service account, which a person may sign in to, and
        not a bridge account, which relays people.
        """
        return is_managed_entity_id(user_id, self.runtime.config, self.runtime_paths)

    async def _remove_guests(
        self,
        record: PersonalRoomRecord,
        guests: set[str],
        state: dict[tuple[str, str], dict],
    ) -> None:
        """Remove members the room does not permit, then tell the room why once."""
        assert record.room_id is not None
        client = self._client()
        # Validation removes only people from a room MindRoom created and only
        # agents from an adopted one. Word the notice before any kick: once the
        # guests are gone, no later validation finds them, so a failure after
        # the kicks would lose it.
        if record.adoption is None:
            reason = _GUEST_REMOVAL_REASON
            notice = _GUEST_REMOVAL_NOTICE.format(owner=record.user_id, guests=", ".join(sorted(guests)))
        else:
            reason = _AGENT_REMOVAL_REASON
            notice = self._agent_removal_notice(guests)
        for user_id in sorted(guests):
            response = await client.room_kick(record.room_id, user_id, reason=reason)
            if not isinstance(response, nio.RoomKickResponse):
                # A guest whose power level matches the agent's stays until
                # someone removes it; other failures are transient.
                forbidden = isinstance(response, nio.RoomKickError) and response.status_code == "M_FORBIDDEN"
                msg = "Personal-room guest removal failed"
                raise (PersonalRoomValidationError if forbidden else RuntimeError)(msg)
        logger.info("personal_room_guests_removed", room_id=record.room_id, removed_count=len(guests))
        content = build_message_content(notice)
        content["msgtype"] = "m.notice"
        membership_event_ids = "|".join(
            str(state.get(("m.room.member", user_id), {}).get("event_id", user_id)) for user_id in sorted(guests)
        )
        delivered = await send_message_result(
            client,
            record.room_id,
            content,
            provenance=UNRESTRICTED_OUTPUT,
            transaction_id=f"personal-guests-{personal_room_digest(f'{record.room_id}|{membership_event_ids}')}",
        )
        if delivered is None:
            logger.warning("Personal-room guest removal notice failed", room_id=record.room_id)

    def _agent_removal_notice(self, agent_ids: set[str]) -> str:
        """Explain why agents left an adopted room and what the owner can do instead."""
        config = self.runtime.config
        prepared = prepared_entity_names_by_user_id(config, self.runtime_paths)
        # A blank display name or an unprepared account shows the Matrix ID.
        names = {
            user_id: (name and config.entity_display_name(name)) or user_id
            for user_id in agent_ids
            for name in (prepared.get(user_id),)
        }
        removed = sorted(names.values())
        # Nobody talks to the owner account, so a new room with it helps nobody.
        owner_id = persisted_owner_matrix_id(self.runtime_paths)
        agents = sorted(name for user_id, name in names.items() if user_id != owner_id)
        notice = _AGENT_REMOVAL_NOTICE.format(agents=join_names(removed, "and"), pronoun=_pronoun(removed))
        if agents:
            notice += _AGENT_REMOVAL_ADVICE.format(agents=join_names(agents, "and"), pronoun=_pronoun(agents))
        return notice

    async def guest_membership_event(self, room: nio.MatrixRoom, user_id: str, membership: str) -> None:
        """Remove a person the owner brought into a personal room, or an agent from an imported one, once seen.

        Never raises: a raising member callback would hold this room's event
        lane, so a failed removal is retried in the background instead.
        """
        if membership not in {"invite", "join", "knock"} or self._settings() is None:
            return
        path = await self._owner_record_path(room, excluding=user_id, imported=self._is_agent(user_id))
        if path is None or await self._remove_guests_now(path, room.room_id):
            return
        pending = self._guest_removal_retries.get(room.room_id)
        if pending is None or pending.done():
            task = create_background_task(
                self._retry_guest_removal(path, room.room_id),
                name=f"personal_room_guest_removal_{room.room_id}",
                owner=self.runtime,
            )
            self._guest_removal_retries[room.room_id] = task
            task.add_done_callback(lambda done: self._forget_guest_removal_retry(room.room_id, done))

    def _forget_guest_removal_retry(self, room_id: str, task: asyncio.Task[None]) -> None:
        if self._guest_removal_retries.get(room_id) is task:
            del self._guest_removal_retries[room_id]

    async def cancel_guest_removal_retries(self, *, timeout_seconds: float) -> None:
        """Cancel sleeping retries so they never spend the shutdown budget."""
        tasks = tuple(self._guest_removal_retries.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=timeout_seconds)

    async def _owner_record_path(self, room: nio.MatrixRoom, *, excluding: str, imported: bool) -> Path | None:
        """Return the record of the member whose created or imported personal room this is, if any.

        Read without the owner's lock, which is only taken once a record
        matches, so a shared room never waits behind an unrelated provisioning.
        """
        for member_id in room.users:
            if member_id == excluding:
                continue
            path = personal_room_record_path(self.runtime_paths, self.agent_name, member_id)
            if not path.is_file():
                continue
            try:
                record = await run_blocking_until_complete(read_personal_room, path)
            except Exception:
                logger.exception("Personal-room record invalid", record=path.name)
                continue
            if record is not None and record.room_id == room.room_id and (record.adoption is not None) == imported:
                return path
        return None

    async def _remove_guests_now(self, path: Path, room_id: str) -> bool:
        """Validate one owner's room under its lock, removing guests; False on failure."""
        try:
            async with async_exclusive_file_lock(path.with_suffix(".lock")):
                record = await run_blocking_until_complete(read_personal_room, path)
                if record is not None and record.room_id == room_id:
                    await self._validate_room(record)
        except PersonalRoomRosterMismatchError as error:
            # Expected until a person changes the room, so no traceback and no retry.
            logger.warning(
                "Personal-room imported roster has unattested members",
                room_id=room_id,
                unexpected_user_ids=error.unexpected_user_ids,
            )
        except Exception:
            logger.exception("Personal-room guest removal failed", room_id=room_id)
            return False
        return True

    async def _retry_guest_removal(self, path: Path, room_id: str) -> None:
        for delay in _GUEST_REMOVAL_RETRY_SECONDS:
            await asyncio.sleep(delay)
            if self._settings() is None or await self._remove_guests_now(path, room_id):
                return

    def _template_values(self, record: PersonalRoomRecord) -> dict[str, str]:
        return {
            "user": record.user_id,
            "room": record.alias,
            "agent": self.runtime.config.agents[self.agent_name].display_name,
        }

    async def _finish(  # noqa: C901, PLR0911, PLR0912 - preserve ordered authorization and receipt boundaries
        self,
        record: PersonalRoomRecord,
        path: Path,
        source_room_id: str,
        *,
        human_joined: bool,
    ) -> None:
        assert record.room_id is not None
        settings = self._current_settings(record.user_id, source_room_id)
        if settings is None:
            return
        client = self._client()
        if settings.requester_admin:
            granted = await ensure_room_admin_power_levels(
                client,
                record.room_id,
                [record.user_id],
                write_allowed=lambda: self._requester_admin_allowed(record, source_room_id),
            )
            if not granted and self._requester_admin_allowed(record, source_room_id):
                msg = "Personal-room admin grant failed"
                raise RuntimeError(msg)
        settings = self._current_settings(record.user_id, source_room_id)
        if settings is None:
            return
        if (settings.avatar is not None or settings.avatar_from_requester) and not record.avatar_done:
            choice = (settings.avatar, settings.avatar_from_requester)
            await self._set_avatar(record, source_room_id)
            if not self._avatar_write_allowed(record, source_room_id, choice):
                return
            record.avatar_done = True
            await run_blocking_until_complete(write_personal_room, path, record)
        if record.welcome_completed or record.welcome_event_id is not None:
            return
        if record.welcome_content is None:
            if not settings.welcome:
                return
            content = build_message_content(
                settings.welcome.format(**self._template_values(record)),
                mentioned_user_ids=[client.user_id] if settings.welcome_dispatch else None,
            )
            if settings.welcome_dispatch:
                content.update(
                    {
                        SOURCE_KIND_KEY: HOOK_DISPATCH_SOURCE_KIND,
                        ORIGINAL_SENDER_KEY: record.user_id,
                        HOOK_SOURCE_KEY: "native:personal_room",
                    },
                )
            else:
                content["msgtype"] = "m.notice"
            record.welcome_content = content
            record.welcome_device_id = client.device_id
            await run_blocking_until_complete(write_personal_room, path, record)
        if not self._welcome_write_allowed(record, source_room_id, human_joined=human_joined):
            return
        if record.welcome_device_id != client.device_id or not client.device_id:
            msg = "Personal-room pending welcome belongs to a different Matrix device"
            raise _PersonalRoomWelcomeDeviceError(msg)
        delivered = await send_message_result(
            client,
            record.room_id,
            record.welcome_content,
            provenance=UNRESTRICTED_OUTPUT,
            transaction_id=f"personal-welcome-{personal_room_digest(record.room_id)}",
            write_allowed=lambda: self._welcome_write_allowed(record, source_room_id, human_joined=human_joined),
        )
        if delivered is None:
            if not self._welcome_write_allowed(record, source_room_id, human_joined=human_joined):
                return
            msg = "Personal-room welcome delivery failed"
            raise RuntimeError(msg)
        record.welcome_event_id = delivered.event_id
        record.welcome_completed = True
        await run_blocking_until_complete(write_personal_room, path, record)

    async def _set_avatar(  # noqa: C901 - recheck policy between Matrix reads and writes
        self,
        record: PersonalRoomRecord,
        source_room_id: str,
    ) -> None:
        assert record.room_id is not None
        client = self._client()
        current = await client.room_get_state_event(record.room_id, "m.room.avatar")
        if isinstance(current, nio.RoomGetStateEventResponse):
            if current.content.get("url"):
                return
        elif not isinstance(current, nio.RoomGetStateEventError) or state_failure(current) is not StateFailure.MISSING:
            msg = "Personal-room avatar state unavailable"
            raise RuntimeError(msg)
        settings = self._current_settings(record.user_id, source_room_id)
        if settings is None:
            return
        if settings.avatar is None and not settings.avatar_from_requester:
            return
        choice = (settings.avatar, settings.avatar_from_requester)
        if settings.avatar is not None:
            success = await set_room_avatar_from_file(
                client,
                record.room_id,
                resolve_config_relative_path(settings.avatar, self.runtime_paths),
                write_allowed=lambda: self._avatar_write_allowed(record, source_room_id, choice),
            )
        else:
            profile = await client.get_profile(record.user_id)
            if not isinstance(profile, nio.ProfileGetResponse):
                msg = "Personal-room requester profile unavailable"
                raise RuntimeError(msg)
            if not profile.avatar_url:
                return
            if not self._avatar_write_allowed(record, source_room_id, choice):
                return
            response = await client.room_put_state(record.room_id, "m.room.avatar", {"url": profile.avatar_url})
            success = isinstance(response, nio.RoomPutStateResponse)
        if not success:
            if not self._avatar_write_allowed(record, source_room_id, choice):
                return
            msg = "Personal-room avatar update failed"
            raise RuntimeError(msg)

    async def _confirm(
        self,
        record: PersonalRoomRecord,
        path: Path,
        settings: PersonalRoomsConfig,
        poster: Callable[[tuple[str | None, str] | None], nio.AsyncClient | None],
    ) -> None:
        if not settings.confirmation or record.confirmation_event_id is not None:
            return
        # A retry keeps the account and device its transaction ID is frozen to, while that account is in the room.
        device_id = record.confirmation_device_id
        source_client = poster((record.confirmation_user_id, device_id) if device_id else None)
        if source_client is None:
            msg = "Personal-room confirmation has no account to send it"
            raise RuntimeError(msg)
        if record.confirmation_content is None:
            record.confirmation_content = build_message_content(
                settings.confirmation.format(**self._template_values(record)),
            )
            record.confirmation_content["msgtype"] = "m.notice"
            record.confirmation_user_id, record.confirmation_device_id = source_client.user_id, source_client.device_id
            await run_blocking_until_complete(write_personal_room, path, record)
        if self._current_settings(record.user_id, record.source_room_id) is None:
            return
        # LEGACY_COMPAT: A record written before confirmation_user_id existed froze only the posting account's device.
        frozen = (record.confirmation_user_id or source_client.user_id, record.confirmation_device_id)
        if not source_client.device_id or frozen != (source_client.user_id, source_client.device_id):
            msg = "Personal-room pending confirmation belongs to a different Matrix account or device"
            raise RuntimeError(msg)
        delivered = await send_message_result(
            source_client,
            record.source_room_id,
            record.confirmation_content,
            provenance=UNRESTRICTED_OUTPUT,
            transaction_id=f"personal-confirmation-{personal_room_digest(record.room_id or record.alias)}",
            write_allowed=lambda: self._current_settings(record.user_id, record.source_room_id) is not None,
        )
        if delivered is None:
            if self._current_settings(record.user_id, record.source_room_id) is None:
                return
            msg = "Personal-room confirmation delivery failed"
            raise RuntimeError(msg)
        record.confirmation_event_id = delivered.event_id
        await run_blocking_until_complete(write_personal_room, path, record)

    async def owner_membership_event(self, room_id: str, user_id: str, membership: str) -> None:
        """Retire observed owner enrollment before current-policy-dependent welcome work."""
        if membership not in {"join", "leave", "ban"}:
            return
        path = personal_room_record_path(self.runtime_paths, self.agent_name, user_id)
        if not path.is_file():
            return
        async with async_exclusive_file_lock(path.with_suffix(".lock")):
            record = await run_blocking_until_complete(read_personal_room, path)
            if record is None or record.room_id != room_id:
                return
            await self._observe_owner_membership(record, path, membership, False)
            if membership != "join":
                return
            settings = self._settings()
            if settings is None or not self._allowed(user_id, room_id):
                return
            roster = await self._validate_room(record)
            await self._finish(
                record,
                path,
                record.resume_source_room_id or record.source_room_id,
                human_joined=roster.get(user_id) == "join",
            )
