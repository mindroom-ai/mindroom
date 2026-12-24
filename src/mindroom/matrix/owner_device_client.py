"""A narrow, ordinary nio sync and marked sends for an owner's dedicated Matrix device."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from itertools import batched
from typing import TYPE_CHECKING, Any

import nio
from aiohttp import ClientResponse
from nio.responses import DeviceList, Rooms
from nio.store import SqliteStore
from nio.store.models import MegolmInboundSessions
from peewee import OP, Expression

from mindroom.matrix.client_session import matrix_client_config, maybe_ssl_context, single_attempt_transport
from mindroom.matrix.marked_client import MarkedMatrixClient
from mindroom.matrix.state_failures import StateFailure, state_failure

if TYPE_CHECKING:
    from pathlib import Path

    from nio.crypto.sessions import InboundGroupSession

    from mindroom.constants import RuntimePaths

__all__ = ["OwnerDeviceClient", "OwnerDeviceRevoked", "check_device_response"]

_FILTER = {"room": {"rooms": []}, "presence": {"types": []}, "account_data": {"types": []}}


class OwnerDeviceRevoked(Exception):  # noqa: N818
    """The homeserver no longer recognizes this device's credentials (not a soft logout)."""


def check_device_response(response: nio.Response) -> None:
    """Distinguish removal from a recoverable failure without retaining the server's message."""
    if isinstance(response, nio.ErrorResponse):
        if response.status_code == "M_UNKNOWN_TOKEN" and not response.soft_logout:
            raise OwnerDeviceRevoked
    elif not isinstance(transport := response.transport_response, ClientResponse) or transport.status < 400:
        return
    msg = "The Matrix device request failed."
    raise ValueError(msg)


class OwnerDeviceClient(MarkedMatrixClient):
    """Run E2EE without bootstrapping or writing the person's cross-signing identity."""

    same_origin_redirects_only = True

    def __init__(
        self,
        homeserver: str,
        runtime_paths: RuntimePaths,
        *,
        owner: str,
        agent: str,
        device_id: str,
        store_path: Path,
        pickle_key: str,
    ) -> None:
        super().__init__(
            homeserver,
            owner,
            agent_user_id=agent,
            device_id=device_id,
            store_path=str(store_path),
            config=replace(
                matrix_client_config(),
                store=SqliteStore,
                store_name="olm.db",
                pickle_key=pickle_key,
                # A sync token must not be acknowledged after a crash if its to-device keys were not saved.
                store_sync_tokens=False,
            ),
            ssl=maybe_ssl_context(homeserver, runtime_paths),
        )
        self._crypto_lock = asyncio.Lock()
        self._recipients: dict[str, frozenset[tuple[str, str, str, str]]] = {}

    @property
    def fingerprint(self) -> str:
        """The device's ed25519 key, to be verified by the owner before cross-signing."""
        assert self.olm is not None
        return self.olm.account.identity_keys["ed25519"]

    async def receive_response(self, response: nio.Response) -> None:
        """Apply incoming keys outside sends; ignore any room or device-list state."""
        if isinstance(response, nio.SyncResponse):
            keys_only = replace(response, rooms=Rooms({}, {}, {}), device_list=DeviceList([], []))
            async with self._crypto_lock:
                await super().receive_response(keys_only)
            return
        if isinstance(
            response,
            (
                nio.KeysQueryResponse,
                nio.KeysQueryError,
                nio.KeysClaimResponse,
                nio.KeysClaimError,
                nio.ShareGroupSessionResponse,
                nio.ToDeviceResponse,
            ),
        ):
            # An empty proxy error can parse as an acknowledgement; do not let nio apply it.
            check_device_response(response)
        token = self.access_token
        await super().receive_response(response)
        if isinstance(response, nio.ErrorResponse) and response.soft_logout:
            self.access_token = token

    async def import_sessions(self, sessions: list[InboundGroupSession]) -> int:
        """Commit and publish short batches, letting sync apply keys between them."""
        assert self.olm is not None
        assert isinstance(self.store, SqliteStore)
        group_store = self.olm.inbound_group_store
        imported = 0
        for batch in batched(sessions, 8, strict=False):
            async with self._crypto_lock:
                if self.process_shutdown_transport_fenced:
                    break
                saved: dict[tuple[str, str, str], InboundGroupSession] = {}
                with self.store.database.atomic():
                    rows = MegolmInboundSessions.select(
                        MegolmInboundSessions.session_id,
                        MegolmInboundSessions.room_id,
                        MegolmInboundSessions.sender_key,
                    ).where(Expression(MegolmInboundSessions.session_id, OP.IN, [session.id for session in batch]))
                    owners = {sid: (room, sender) for sid, room, sender in rows.tuples().execute(self.store.database)}
                    for session in batch:
                        scope = session.room_id, session.sender_key
                        if owners.setdefault(session.id, scope) != scope:
                            continue
                        key = session.room_id, session.sender_key, session.id
                        known = saved.get(key) or group_store.get(*key)
                        if known is None or session.first_known_index < known.first_known_index:
                            self.store.save_inbound_group_session(session)
                            saved[key] = session
                for (room, sender, session_id), session in saved.items():
                    group_store[room][sender][session_id] = session
                imported += len(saved)
            await asyncio.sleep(0)
        return imported

    async def upload_identity(self) -> None:
        """Publish this device's public keys before offering it for verification."""
        if self.should_upload_keys:
            with single_attempt_transport():
                check_device_response(await self.keys_upload())

    async def sync_keys(self) -> None:
        """Receive to-device keys without subscribing to room state or tracking recipients."""
        with single_attempt_transport():
            response = await self.sync(
                timeout=30_000 if self.next_batch else 0,
                sync_filter=_FILTER,
                set_presence="offline",
            )
            check_device_response(response)
            async with self._crypto_lock:
                await self.upload_identity()
                if self.should_query_keys:
                    check_device_response(await self.keys_query())
                if self.should_claim_keys:
                    check_device_response(await self.keys_claim(self.get_users_for_key_claiming()))
                for message in list(self.outgoing_to_device_messages):
                    check_device_response(await self.to_device(message))

    async def confirm_room_encryption(self, room_id: str) -> bool:
        """Verify encryption before preparing a send, remembering it once learned."""
        response = await self.room_get_state_event(room_id, "m.room.encryption")
        if isinstance(response, nio.RoomGetStateEventResponse):
            if room_id not in self.encrypted_rooms and self.store is not None:
                self.store.save_encrypted_rooms([room_id])
            self.encrypted_rooms.add(room_id)
        elif (
            not isinstance(response, nio.RoomGetStateEventError) or state_failure(response) is not StateFailure.MISSING
        ):
            msg = response.message if isinstance(response, nio.ErrorResponse) else "Unable to verify room encryption."
            raise nio.LocalProtocolError(msg)
        self.rooms[room_id] = room = nio.MatrixRoom(room_id, self.user_id, encrypted=room_id in self.encrypted_rooms)
        return room.encrypted

    async def _prepare_recipients(self, room_id: str, ignore_unverified_devices: bool) -> None:
        joined = await self.joined_members(room_id)
        check_device_response(joined)
        assert isinstance(joined, nio.JoinedMembersResponse)
        room = nio.MatrixRoom(room_id, self.user_id, encrypted=True)
        room.members_synced = True
        for member in joined.members:
            room.add_member(member.user_id, member.display_name, member.avatar_url)
        keys = await self.keys_query(room.users)
        assert isinstance(keys, nio.KeysQueryResponse)
        # Omitted users (including unreachable servers) contribute no cached devices.
        for user in room.users.keys() - keys.device_keys.keys():
            room.remove_member(user)
        self.rooms[room_id] = room
        devices = tuple(device for user in room.users for device in self.device_store.active_user_devices(user))
        snapshot = frozenset((device.user_id, device.id, device.curve25519, device.ed25519) for device in devices)
        assert self.olm is not None
        if snapshot != self._recipients.get(room_id):
            self.olm.outbound_group_sessions.pop(room_id, None)
        if self.olm.should_share_group_session(room_id):
            await self.share_group_session(room_id, ignore_unverified_devices)
            group = self.olm.outbound_group_sessions[room_id]
            covered = group.users_shared_with | group.users_ignored
            if any(
                (device.user_id, device.id) not in covered and self.olm.session_store.get(device.curve25519)
                for device in devices
            ):
                msg = "The Matrix room keys could not be shared."
                raise nio.LocalProtocolError(msg)
        self._recipients[room_id] = snapshot

    async def room_send(
        self,
        room_id: str,
        message_type: str,
        content: dict[Any, Any],
        tx_id: str | None = None,
        ignore_unverified_devices: bool = False,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        """Prepare an encrypted send from fresh joined membership and device keys, not the sync cache."""
        async with self._crypto_lock:
            if (room := self.rooms.get(room_id)) is None or not room.encrypted:
                if not await self.confirm_room_encryption(room_id):
                    return await super().room_send(room_id, message_type, content, tx_id, ignore_unverified_devices)
                if room is not None:
                    msg = "Room encryption changed during preparation. Retry the send."
                    raise nio.LocalProtocolError(msg)
            # Install the new roster only after querying keys, so nio does not invalidate on profile-only changes.
            self.rooms.pop(room_id)
            assert self.olm is not None
            try:
                await self._prepare_recipients(room_id, ignore_unverified_devices)
                return await super().room_send(room_id, message_type, content, tx_id, ignore_unverified_devices)
            except BaseException:
                # A cancelled or failed share may have delivered keys even if nio still calls it unshared.
                self.olm.outbound_group_sessions.pop(room_id, None)
                raise
            finally:
                self.rooms.pop(room_id, None)

    async def close(self) -> None:
        """Close both the HTTP session and the ordinary nio SQLite handle."""
        try:
            await super().close()
        finally:
            if isinstance(self.store, SqliteStore) and not self.store.database.is_closed():
                self.store.database.close()
