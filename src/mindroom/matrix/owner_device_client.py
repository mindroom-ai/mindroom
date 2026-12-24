"""A narrow, ordinary nio sync and marked sends for an owner's dedicated Matrix device."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import nio
from nio.store import SqliteStore

from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.matrix.client_session import matrix_client_config, maybe_ssl_context
from mindroom.matrix.marked_client import MarkedMatrixClient
from mindroom.matrix.owner_device_keys import save_megolm_sessions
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
        self._response_lock = asyncio.Lock()

    @property
    def fingerprint(self) -> str:
        """The device's ed25519 key, to be verified by the owner before cross-signing."""
        assert self.olm is not None
        return self.olm.account.identity_keys["ed25519"]

    async def receive_response(self, response: nio.Response) -> None:
        """Wait for the import commit before applying state or keys from an in-flight sync."""
        async with self._response_lock:
            token = self.access_token
            await super().receive_response(response)
            if isinstance(response, nio.ErrorResponse) and response.soft_logout:
                # Do not forget the cached credential; retry it without re-logging in as the person.
                self.access_token = token

    async def import_sessions(self, sessions: list[InboundGroupSession]) -> int:
        """Commit the new keys before publishing them to nio, serializing with sync state application."""
        async with self._response_lock:
            return await run_coroutine_until_complete(self._import_sessions(sessions))

    async def _import_sessions(self, sessions: list[InboundGroupSession]) -> int:
        assert self.olm is not None
        assert isinstance(self.store, SqliteStore)
        group_store = self.olm.inbound_group_store
        selected: dict[tuple[str, str, str], InboundGroupSession] = {}
        for session in sessions:
            key = session.room_id, session.sender_key, session.id
            known = selected.get(key) or group_store.get(*key)
            if known is None or session.first_known_index < known.first_known_index:
                selected[key] = session
        if selected:
            await run_blocking_until_complete(
                partial(
                    save_megolm_sessions,
                    self.store.database_path,
                    self.store.user_id,
                    self.store.device_id,
                    self.store.pickle_key,
                    list(selected.values()),
                ),
            )
            for (room, sender, session_id), session in selected.items():
                group_store[room][sender][session_id] = session
        return len(selected)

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
