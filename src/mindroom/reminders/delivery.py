"""Deliver a reminder only to its owner's live, encrypted two-party DM."""

from __future__ import annotations

import asyncio
import weakref
from contextlib import suppress
from html import escape
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable
from urllib.parse import quote

import nio
from aiohttp import ClientError, ClientResponse

from mindroom.constants import EXACT_MENTIONS_KEY, ROUTER_AGENT_NAME, WAKE_MENTIONED_KEY
from mindroom.matrix.filtered_state import read_filtered_room_state
from mindroom.matrix_content_keys import MEMBER_NOTIFICATION_CONTENT_KEY
from mindroom.reminders.models import DeliveryError
from mindroom.room_steward import room_poster

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from contextlib import AbstractContextManager

    from nio.crypto.sessions import OutboundGroupSession

    from mindroom.bot import AgentBot
    from mindroom.reminders.models import ReminderRecord
    from mindroom.reminders.store import ReminderStore

__all__ = ["ReminderDelivery", "is_private_dm"]

_ALGORITHM = "m.megolm.v1.aes-sha2"
_CONTENT_KEY = "io.mindroom.reminder"
_PRIVACY_STATE_TYPES = ("m.room.member", "m.room.encryption", "m.room.join_rules", "m.room.history_visibility")


@runtime_checkable
class _ScopedSendClient(Protocol):
    def scoped_room_send(
        self,
        room_id: str,
        tx_id: str,
        authorize: Callable[[], bool],
        *,
        wire_event_type: str,
    ) -> AbstractContextManager[None]:
        """Fence the final wire send by transaction, event type and live authorization."""


def _sender(bots: Mapping[str, AgentBot], room_id: str) -> AgentBot | None:
    router = bots.get(ROUTER_AGENT_NAME)
    if router is not None and router.running and router.client is not None:
        return router
    return room_poster(bots, room_id)


async def _encrypted_room_or_subscribe(bot: AgentBot, client: nio.AsyncClient, room: str) -> nio.MatrixRoom | None:
    """Return the synced encrypted room, or request its state for the next attempt."""
    cached = client.rooms.get(room)
    if cached is not None and cached.encrypted:
        return cached
    subscribe = getattr(bot, "ensure_sliding_room_subscription", None)
    if subscribe is not None:
        await subscribe(room)
    return None


def _recipient_keys_ready(client: nio.AsyncClient, owner: str) -> bool:
    # Nio leaves users omitted by a partial HTTP 200 response queued for a later query.
    return (
        (olm := client.olm) is not None
        and owner not in client.users_for_key_query
        and any(not peer.blacklisted for peer in olm.device_store.active_user_devices(owner))
    )


def _shared_recipient_session(client: nio.AsyncClient, room: str, owner: str) -> OutboundGroupSession | None:
    olm = client.olm
    if olm is None or (session := olm.outbound_group_sessions.get(room)) is None or not session.shared:
        return None
    if any(uid not in (client.user_id, owner) for uid, _ in session.users_shared_with):
        return None
    shared_owner_devices = {device_id for uid, device_id in session.users_shared_with if uid == owner}
    eligible_owner_devices = {peer.id for peer in olm.device_store.active_user_devices(owner) if not peer.blacklisted}
    if not shared_owner_devices or not shared_owner_devices <= eligible_owner_devices:
        return None
    return session


async def _prepare_recipient_session(client: nio.AsyncClient, room: str, owner: str) -> OutboundGroupSession | None:
    session = _shared_recipient_session(client, room, owner)
    if session is not None and not session.expired:
        return session
    client.invalidate_outbound_session(room)
    await client.share_group_session(room, ignore_unverified_devices=True)
    session = _shared_recipient_session(client, room, owner)
    if session is None:
        # Nio can mark a group shared even when a partial key claim yielded no recipient.
        client.invalidate_outbound_session(room)
    return session


async def is_private_dm(client: nio.AsyncClient, room: str, sender: str, owner: str) -> bool | None:
    """Read live state, returning None when it cannot be checked."""
    membership = await _dm_owner_membership(client, room, sender, owner)
    return None if membership is None else bool(membership)


async def _dm_owner_membership(
    client: nio.AsyncClient,
    room: str,
    sender: str,
    owner: str,
) -> Literal["join", "invite", False] | None:
    """Return the owner's verified membership, False for unsafe state, or None for an unreadable snapshot."""
    response = await read_filtered_room_state(client, room, _PRIVACY_STATE_TYPES)
    if not isinstance(response, nio.RoomGetStateResponse):
        # An unreadable state is not a reason to provision another room.
        return False if response.status_code in {"M_FORBIDDEN", "M_NOT_FOUND"} else None
    if (
        response.room_id != room
        or getattr(response, "has_dropped_untyped_state_event", False)
        or any(kind in _PRIVACY_STATE_TYPES for kind in getattr(response, "dropped_state_event_types", ()))
    ):
        return None
    state = {}
    for event in response.events:
        if (kind := event["type"]) in _PRIVACY_STATE_TYPES:
            if not isinstance(content := event.get("content"), dict):
                return None
            state[kind, event["state_key"]] = content
    memberships = {
        key: content.get("membership") for (event_type, key), content in state.items() if event_type == "m.room.member"
    }
    if any(status not in ("join", "invite", "leave", "ban", "knock") for status in memberships.values()):
        return None
    membership = memberships.get(owner)
    history_visibility = state.get(("m.room.history_visibility", ""), {}).get("history_visibility")
    if (
        state.get(("m.room.join_rules", ""), {}).get("join_rule") == "invite"
        and state.get(("m.room.encryption", ""), {}).get("algorithm") == _ALGORITHM
        and memberships.get(sender) == "join"
        and membership in ("join", "invite")
        and (membership == "join" or history_visibility in ("invited", "shared", "world_readable"))
        and all(member in {sender, owner} or status not in {"join", "invite"} for member, status in memberships.items())
    ):
        return membership
    return False


async def _create_dm(client: nio.AsyncClient, owner: str) -> str | None:
    # is_direct marks even the pending m.room.member invite for is_dm_room / leave_non_dm_rooms.
    response = await client.room_create(
        is_direct=True,
        preset=nio.RoomPreset.private_chat,
        invite=[owner],
        power_level_override={"invite": 50},
        initial_state=[
            {"type": "m.room.encryption", "state_key": "", "content": {"algorithm": _ALGORITHM}},
            {"type": "m.room.history_visibility", "state_key": "", "content": {"history_visibility": "invited"}},
        ],
    )
    return response.room_id if isinstance(response, nio.RoomCreateResponse) else None


async def _direct_rooms(client: nio.AsyncClient) -> dict[str, list[str]] | None:
    """Read the sender's DM hints, distinguishing missing account data from a failed read."""
    try:
        response = await client.list_direct_rooms()
    except (ClientError, nio.LocalProtocolError, TimeoutError):
        return None
    if (
        isinstance(response, nio.DirectRoomsResponse)
        and isinstance(response.transport_response, ClientResponse)
        and response.transport_response.status == 200
    ):
        return response.rooms
    if isinstance(response, nio.DirectRoomsErrorResponse) and response.status_code == "M_NOT_FOUND":
        return {}
    return None


async def _find_direct_dm(
    client: nio.AsyncClient,
    sender: str,
    owner: str,
    *,
    source_room: str,
    stored: str | None,
) -> tuple[str, Literal["join", "invite"]] | Literal[False] | None:
    """Prefer a verified join; return False for no match or None when discovery is inconclusive."""
    direct_rooms = await _direct_rooms(client)
    if direct_rooms is None:
        return None
    invited = None
    unreadable = False
    for candidate in direct_rooms.get(owner, ()):
        if candidate in (source_room, stored):
            continue
        membership = await _dm_owner_membership(client, candidate, sender, owner)
        if membership == "join":
            return candidate, membership
        if membership == "invite" and invited is None:
            invited = candidate
        elif membership is None:
            unreadable = True
    if unreadable:
        return None
    return (invited, "invite") if invited is not None else False


async def _mark_direct(client: nio.AsyncClient, sender: str, owner: str, room: str) -> bool:
    rooms = await _direct_rooms(client)
    if rooms is None:
        return False
    if room in rooms.get(owner, ()):
        return True
    data = nio.Api.to_json({**rooms, owner: [*rooms.get(owner, ()), room]})
    result = await client.send(
        "PUT",
        f"/_matrix/client/v3/user/{quote(sender, safe='')}/account_data/m.direct",
        data,
        {"Authorization": f"Bearer {client.access_token}", "Content-Type": "application/json"},
    )
    result.release()
    return result.status == 200


def _content(record: ReminderRecord, *, via: str) -> dict[str, Any]:
    permalink = f"https://matrix.to/#/{quote(record.room_id, safe='!:')}/{quote(record.event_id, safe='$:')}"
    if via:
        permalink += f"?via={quote(via, safe='')}"
    note = record.note
    return {
        "msgtype": "m.text",
        "body": f"Reminder: {permalink}" + (f"\n\n{note}" if note else ""),
        "format": "org.matrix.custom.html",
        "formatted_body": f'<p>Reminder: <a href="{escape(permalink)}">Open message</a></p>'
        + (f"<p>{escape(note)}</p>" if note else ""),
        MEMBER_NOTIFICATION_CONTENT_KEY: True,
        EXACT_MENTIONS_KEY: True,
        WAKE_MENTIONED_KEY: False,
        "m.mentions": {"user_ids": [record.user_id]},
        _CONTENT_KEY: {
            "reminder_id": record.reminder_id,
            "room_id": record.room_id,
            "event_id": record.event_id,
            "thread_root_id": record.thread_root_id,
            "due_at": record.public().model_dump(mode="json")["due_at"],
        },
    }


class ReminderDelivery:
    """Resolve, verify and send to a private DM, never to the source room."""

    def __init__(
        self,
        store: ReminderStore,
        send_message: Callable[[nio.AsyncClient, str, dict[str, Any], str], Awaitable[bool]],
    ) -> None:
        self._store = store
        self._send_message = send_message
        self._dm_locks: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = weakref.WeakValueDictionary()
        self._account_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    async def send(self, record: ReminderRecord, bots: Mapping[str, AgentBot]) -> DeliveryError | None:
        """Return a bounded error code, or none if Matrix accepted this transaction."""
        pinned = record.delivery_room_id
        if pinned is None:
            bot = _sender(bots, record.room_id)
        else:
            # The live fleet can change without invalidating a transaction on the original account.
            bot = next(
                (
                    candidate
                    for candidate in bots.values()
                    if candidate.running
                    and candidate.client is not None
                    and candidate.client.user_id == record.delivery_sender_id
                ),
                None,
            )
        if bot is None or not isinstance(client := bot.client, _ScopedSendClient) or not client.device_id:
            return DeliveryError.NO_SENDER
        sender, device, owner = client.user_id, client.device_id, record.user_id
        if pinned is not None and device != record.delivery_device_id:
            return DeliveryError.REPLAY_UNSAFE
        if client.olm is None or sender == owner:
            return DeliveryError.NO_SENDER
        try:
            async with self._dm_locks.setdefault((sender, owner), asyncio.Lock()):
                room = pinned or await self._dm(client, sender, owner, record.room_id)
                # Re-read at the last possible point before pinning and attempting a send.
                if room is not None:
                    membership = room != record.room_id and await _dm_owner_membership(client, room, sender, owner)
                    if membership:
                        return await self._send_verified(
                            record,
                            bot,
                            client,
                            room,
                            sender=sender,
                            device=device,
                            invited=membership == "invite",
                        )
                    if pinned is not None and membership is False:
                        return DeliveryError.REPLAY_UNSAFE
        except (ClientError, nio.LocalProtocolError, TimeoutError):
            pass
        return DeliveryError.DM_UNAVAILABLE

    async def _dm(self, client: nio.AsyncClient, sender: str, owner: str, source_room: str) -> str | None:
        room = await self._store.dm_room(sender, owner)
        membership = (
            room is not None and room != source_room and await _dm_owner_membership(client, room, sender, owner)
        )
        if membership is None:
            return None
        if membership != "join":
            existing = await _find_direct_dm(client, sender, owner, source_room=source_room, stored=room)
            if existing is None:
                return None
            if existing is not False:
                existing_room, existing_membership = existing
                if existing_membership == "join" or membership is False:
                    await self._store.remember_dm(sender, owner, existing_room)
                    return existing_room
            if membership is False:
                room = await _create_dm(client, owner)
                if room is None or room == source_room:
                    return None
                await self._store.remember_dm(sender, owner, room)
        assert room is not None
        # m.direct is one read-modify-write per sender, even for different reminder owners.
        async with self._account_locks.setdefault(sender, asyncio.Lock()):
            if membership == "join":
                with suppress(ClientError, nio.LocalProtocolError, TimeoutError):
                    await _mark_direct(client, sender, owner, room)
                return room
            return room if await _mark_direct(client, sender, owner, room) else None

    async def _send_verified(
        self,
        record: ReminderRecord,
        bot: AgentBot,
        client: nio.AsyncClient,
        room: str,
        *,
        sender: str,
        device: str,
        invited: bool,
    ) -> DeliveryError | None:
        assert isinstance(client, _ScopedSendClient)
        assert record.lease_token is not None
        assert record.lease_expires_at_ms is not None
        expires = record.lease_expires_at_ms

        olm = client.olm
        if olm is None or (cached := await _encrypted_room_or_subscribe(bot, client, room)) is None:
            return DeliveryError.DM_UNAVAILABLE
        owner = record.user_id
        members = {sender, owner}
        group: OutboundGroupSession | None = None

        def session_live() -> bool:
            return (
                self._store.clock() < expires
                and bot.running
                and bot.client is client
                and (client.user_id, client.device_id) == (sender, device)
                and client.rooms.get(room) is cached
                and cached.encrypted
                and client.olm is olm
            )

        def allowed() -> bool:
            return (
                session_live()
                and cached.members_synced
                and cached.users.keys() == members
                and _recipient_keys_ready(client, owner)
                # Once prepared, reject a wire send if nio replaced the verified group session.
                and (group is None or _shared_recipient_session(client, room, owner) is group)
            )

        if not session_live() or not cached.users.keys() <= members:
            # Don't override an unexpected participant that sync may have observed since the state read.
            return DeliveryError.DM_UNAVAILABLE
        # Sliding Sync can omit quiet members. The verified full state includes the owner even while invited,
        # unlike /joined_members. Fill in missing recipients without copying their profiles.
        added_sender = cached.add_member(sender, None, None)
        if cached.add_member(owner, None, None, invited=invited) or added_sender:
            client.invalidate_outbound_session(room)
            olm.update_tracked_users(cached)
        cached.members_synced = True
        if not _recipient_keys_ready(client, owner):
            await client.keys_query(user_set=members)
        if not allowed() or (group := await _prepare_recipient_session(client, room, owner)) is None:
            return DeliveryError.DM_UNAVAILABLE
        if not await self._store.pin_delivery_attempt(record.reminder_id, record.lease_token, room, sender, device):
            return DeliveryError.REPLAY_UNSAFE
        tx = f"mindroom-reminder-{record.reminder_id}-r{record.revision}"
        with client.scoped_room_send(room, tx, allowed, wire_event_type="m.room.encrypted"):
            if not allowed():
                return DeliveryError.SEND_FAILED
            sent = await self._send_message(client, room, _content(record, via=sender.partition(":")[2]), tx)
        return None if sent else DeliveryError.SEND_FAILED
