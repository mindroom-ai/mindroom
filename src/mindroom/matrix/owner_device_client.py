"""A narrow, ordinary nio sync and marked sends for an owner's dedicated Matrix device."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from itertools import batched
from typing import TYPE_CHECKING, Any

import nio
from nio.store import SqliteStore

from mindroom.matrix.client_session import matrix_client_config, maybe_ssl_context
from mindroom.matrix.marked_client import MarkedMatrixClient
from mindroom.matrix.state_failures import StateFailure, state_failure

if TYPE_CHECKING:
    from pathlib import Path

    from nio.crypto.sessions import InboundGroupSession

    from mindroom.constants import RuntimePaths

__all__ = ["OwnerDeviceClient", "OwnerDeviceRevoked", "check_device_response"]

_FILTER = {
    "presence": {"types": []},
    "account_data": {"types": []},
    "room": {
        "ephemeral": {"types": []},
        "account_data": {"types": []},
        "timeline": {"types": ["m.room.member", "m.room.encryption"], "limit": 50},
        "state": {"types": ["m.room.encryption", "m.room.member", "m.room.history_visibility"]},
    },
}


class OwnerDeviceRevoked(Exception):  # noqa: N818
    """The homeserver no longer recognizes this device's credentials (not a soft logout)."""


def check_device_response(response: nio.Response) -> None:
    """Distinguish removal from a recoverable failure without retaining the server's message."""
    if isinstance(response, nio.ErrorResponse):
        if response.status_code == "M_UNKNOWN_TOKEN" and not response.soft_logout:
            raise OwnerDeviceRevoked
        msg = "The Matrix device request failed."
        raise ValueError(msg)  # noqa: TRY004 - a valid response reported a remote failure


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
                max_timeouts=0,
                max_limit_exceeded=0,
                request_timeout=15,
            ),
            ssl=maybe_ssl_context(homeserver, runtime_paths),
        )
        self._initial_sync = True
        # Nio can persist encrypted-room state on a thread while applying a sync response.
        self._response_lock = asyncio.Lock()

    @property
    def fingerprint(self) -> str:
        """The device's ed25519 key, to be verified by the owner before cross-signing."""
        assert self.olm is not None
        return self.olm.account.identity_keys["ed25519"]

    async def receive_response(self, response: nio.Response) -> None:
        """Keep the cached credential on soft logout so a retry does not log in again as the owner."""
        async with self._response_lock:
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
            async with self._response_lock:
                if self.process_shutdown_transport_fenced:
                    break
                saved: dict[tuple[str, str, str], InboundGroupSession] = {}
                with self.store.database.atomic():
                    for session in batch:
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
            check_device_response(await self.keys_upload())

    async def sync_keys(self) -> None:
        """Poll only state and device traffic; service ordinary nio's crypto queues."""
        async with asyncio.timeout(50):
            response = await self.sync(
                timeout=0 if self._initial_sync else 30_000,
                sync_filter=_FILTER,
                full_state=True if self._initial_sync else None,
                set_presence="offline",
            )
            check_device_response(response)
            self._initial_sync = False
            await self.upload_identity()
            if self.should_query_keys:
                check_device_response(await self.keys_query())
            if self.should_claim_keys:
                check_device_response(await self.keys_claim(self.get_users_for_key_claiming()))
            for message in list(self.outgoing_to_device_messages):
                check_device_response(await self.to_device(message))

    async def confirm_room_encryption(self, room_id: str) -> bool:
        """Verify room encryption against the homeserver before any outbound content is prepared."""
        room = self.rooms.get(room_id)
        response = await self.room_get_state_event(room_id, "m.room.encryption")
        if isinstance(response, nio.RoomGetStateEventResponse):
            encrypted = True
        elif isinstance(response, nio.RoomGetStateEventError) and state_failure(response) is StateFailure.MISSING:
            encrypted = room_id in self.encrypted_rooms or (room is not None and room.encrypted)
        else:
            msg = (
                response.message
                if isinstance(response, nio.ErrorResponse)
                else "Unable to verify whether the room is encrypted."
            )
            raise nio.LocalProtocolError(msg)
        if room is None:
            room = self.rooms.setdefault(room_id, nio.MatrixRoom(room_id, self.user_id, encrypted=encrypted))
        if encrypted:
            room.encrypted = True
            self.encrypted_rooms.add(room_id)
        return encrypted

    async def room_send(
        self,
        room_id: str,
        message_type: str,
        content: dict[Any, Any],
        tx_id: str | None = None,
        ignore_unverified_devices: bool = False,
    ) -> nio.RoomSendResponse | nio.RoomSendError:
        """Recheck uncached plaintext at send time, including rooms joined but not yet seen in sync."""
        room = self.rooms.get(room_id)
        if (room is None or not room.encrypted) and await self.confirm_room_encryption(room_id):
            # A previously prepared media upload may be plaintext. Do not carry it over into ciphertext.
            msg = "Room encryption changed during preparation. Retry the send."
            raise nio.LocalProtocolError(msg)
        return await super().room_send(room_id, message_type, content, tx_id, ignore_unverified_devices)

    async def close(self) -> None:
        """Close both the HTTP session and the ordinary nio SQLite handle."""
        try:
            await super().close()
        finally:
            if isinstance(self.store, SqliteStore) and not self.store.database.is_closed():
                self.store.database.close()
