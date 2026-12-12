"""Deliver a reminder only to its owner's live, encrypted two-party DM."""

from __future__ import annotations

import asyncio
import weakref
from html import escape
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import nio
from aiohttp import ClientError, ClientResponse

from mindroom.constants import EXACT_MENTIONS_KEY, ROUTER_AGENT_NAME, WAKE_MENTIONED_KEY
from mindroom.matrix.client_delivery import send_message_result
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix_content_keys import MEMBER_NOTIFICATION_CONTENT_KEY
from mindroom.reminders.models import DeliveryError
from mindroom.room_steward import room_poster
from mindroom.turn_restrictions import DENY_ALL

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.bot import AgentBot
    from mindroom.reminders.models import ReminderRecord
    from mindroom.reminders.store import ReminderStore

__all__ = ["ReminderDelivery", "is_private_dm"]

_ALGORITHM = "m.megolm.v1.aes-sha2"
_CONTENT_KEY = "io.mindroom.reminder"


def _sender(bots: Mapping[str, AgentBot], room_id: str) -> AgentBot | None:
    router = bots.get(ROUTER_AGENT_NAME)
    if router is not None and router.running and router.client is not None:
        return router
    return room_poster(bots, room_id)


async def is_private_dm(client: nio.AsyncClient, room: str, sender: str, owner: str) -> bool | None:
    """Read live state, returning None when it cannot be checked."""
    response = await client.room_get_state(room)
    if not isinstance(response, nio.RoomGetStateResponse):
        if response.status_code in {"M_FORBIDDEN", "M_NOT_FOUND"}:
            return False
        return None  # An unreadable state is not a reason to provision another room.
    state = {(event["type"], event["state_key"]): event["content"] for event in response.events}
    memberships = {
        key: content.get("membership") for (event_type, key), content in state.items() if event_type == "m.room.member"
    }
    return (
        state.get(("m.room.join_rules", ""), {}).get("join_rule") == "invite"
        and state.get(("m.room.encryption", ""), {}).get("algorithm") == _ALGORITHM
        and memberships.get(sender) == "join"
        and memberships.get(owner) in {"join", "invite"}
        and all(member in {sender, owner} or status not in {"join", "invite"} for member, status in memberships.items())
    )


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


async def _mark_direct(client: nio.AsyncClient, sender: str, owner: str, room: str) -> bool:
    response = await client.list_direct_rooms()
    if (
        isinstance(response, nio.DirectRoomsResponse)
        and isinstance(response.transport_response, ClientResponse)
        and response.transport_response.status == 200
    ):
        rooms = response.rooms
    elif isinstance(response, nio.DirectRoomsErrorResponse) and response.status_code == "M_NOT_FOUND":
        rooms = {}
    else:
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


def _content(record: ReminderRecord) -> dict[str, Any]:
    permalink = f"https://matrix.to/#/{quote(record.room_id, safe='!:')}/{quote(record.event_id, safe='$:')}"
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

    def __init__(self, store: ReminderStore) -> None:
        self._store = store
        self._dm_locks: weakref.WeakValueDictionary[tuple[str, str], asyncio.Lock] = weakref.WeakValueDictionary()
        self._account_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()

    async def send(self, record: ReminderRecord, bots: Mapping[str, AgentBot]) -> DeliveryError | None:
        """Return a bounded error code, or none if Matrix accepted this transaction."""
        bot = _sender(bots, record.room_id)
        if bot is None or not isinstance(client := bot.client, MindRoomAsyncClient) or not client.device_id:
            return DeliveryError.NO_SENDER
        sender, device, owner = client.user_id, client.device_id, record.user_id
        if record.delivery_room_id is not None and (sender, device) != (
            record.delivery_sender_id,
            record.delivery_device_id,
        ):
            return DeliveryError.REPLAY_UNSAFE
        if client.olm is None or sender == owner:
            return DeliveryError.NO_SENDER
        try:
            async with self._dm_locks.setdefault((sender, owner), asyncio.Lock()):
                pinned = record.delivery_room_id
                room = pinned or await self._dm(client, sender, owner, record.room_id)
                # Re-read at the last possible point before pinning and attempting a send.
                if room is not None:
                    private = room != record.room_id and await is_private_dm(client, room, sender, owner)
                    if private:
                        return await self._send_verified(record, bot, client, room, sender=sender, device=device)
                    if pinned is not None and private is False:
                        return DeliveryError.REPLAY_UNSAFE
        except (ClientError, nio.LocalProtocolError, TimeoutError):
            pass
        return DeliveryError.DM_UNAVAILABLE

    async def _dm(self, client: nio.AsyncClient, sender: str, owner: str, source_room: str) -> str | None:
        room = await self._store.dm_room(sender, owner)
        private = room is not None and room != source_room and await is_private_dm(client, room, sender, owner)
        if private is None:
            return None
        if not private:
            room = await _create_dm(client, owner)
            if room is None or room == source_room:
                return None
            await self._store.remember_dm(sender, owner, room)
        assert room is not None
        # m.direct is one read-modify-write per sender, even for different reminder owners.
        async with self._account_locks.setdefault(sender, asyncio.Lock()):
            return room if await _mark_direct(client, sender, owner, room) else None

    async def _send_verified(
        self,
        record: ReminderRecord,
        bot: AgentBot,
        client: MindRoomAsyncClient,
        room: str,
        *,
        sender: str,
        device: str,
    ) -> DeliveryError | None:
        assert record.lease_token is not None
        assert record.lease_expires_at_ms is not None
        expires = record.lease_expires_at_ms

        def allowed() -> bool:
            cached = client.rooms.get(room)
            return (
                self._store.clock() < expires
                and bot.running
                and bot.client is client
                and (client.user_id, client.device_id) == (sender, device)
                and cached is not None
                and cached.encrypted
                and client.olm is not None
                and cached.users.keys() == {sender, record.user_id}
            )

        # Wait for sync to establish encrypted membership before pinning. The write scope also enforces
        # encrypted-only on the actual PUT, even if nio's room cache changes as it prepares the event.
        if not allowed():
            return DeliveryError.DM_UNAVAILABLE
        # A /joined_members refresh alone excludes pending invitees from nio's key-sharing roster. The full
        # state read just established that this synced roster is complete, including the intended invitee.
        client.rooms[room].members_synced = True
        if client.should_query_keys:
            await client.keys_query()
        if not await self._store.pin_delivery_attempt(record.reminder_id, record.lease_token, room, sender, device):
            return DeliveryError.REPLAY_UNSAFE
        tx = f"mindroom-reminder-{record.reminder_id}-r{record.revision}"
        with client.scoped_room_send(room, tx, allowed, wire_event_type="m.room.encrypted"):
            if not allowed():
                return DeliveryError.SEND_FAILED
            result = await send_message_result(
                client,
                room,
                _content(record),
                provenance=TurnOutput(DENY_ALL),
                operation="reminder_delivery",
                transaction_id=tx,
            )
        return DeliveryError.SEND_FAILED if result is None else None
