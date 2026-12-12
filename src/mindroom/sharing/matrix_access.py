"""Matrix room authorization and fenced delivery for private sharing."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import nio
from aiohttp import ClientError

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import HOOK_MESSAGE_RECEIVED_DEPTH_KEY, SKIP_MENTIONS_KEY
from mindroom.contacts.store import is_contact_room
from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailure,
    MatrixDeliveryFailureKind,
    prepare_message_content,
    resolve_room_encryption_outcome,
    send_frozen_outcome,
)
from mindroom.matrix.client_room_admin import get_room_members
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.message_builder import build_message_content
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT, FrozenContent
from mindroom.matrix.room_power import send_power_level, user_power_level
from mindroom.matrix.room_reconciliation import read_room_state
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.sharing.models import (
    ConflictError,
    DefiniteDeliveryRefusalError,
    DeliveryUnavailableError,
    ForbiddenError,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection
    from collections.abc import Set as AbstractSet

    from mindroom.bot import AgentBot
    from mindroom.constants import RuntimePaths
    from mindroom.matrix.room_reconciliation import RoomStateSnapshot
    from mindroom.sharing.models import DeliveryIntent

__all__ = ["READ_FAILURES", "MatrixSharingAccess"]

_OPERATION = "private_share"
READ_FAILURES = (ClientError, OSError, nio.LocalProtocolError, ValueError)


async def _live_encryption(client: nio.AsyncClient, room_id: str) -> bool | MatrixDeliveryFailure:
    return await resolve_room_encryption_outcome(client, room_id, operation=_OPERATION, verify_plaintext=True)


@dataclass(frozen=True)
class _MatrixRoom:
    room_id: str
    client: MindRoomAsyncClient
    sender_id: str
    device_id: str
    encrypted: bool

    async def prepare(self, body: str, thread: str | None) -> str:
        """Render and freeze a notice that neither mentions nor wakes agents."""
        content = build_message_content(
            body,
            thread_event_id=thread,
            latest_thread_event_id=thread,
            extra_content={
                "msgtype": "m.notice",
                "m.mentions": {},
                SKIP_MENTIONS_KEY: True,
                HOOK_MESSAGE_RECEIVED_DEPTH_KEY: 1,
            },
        )
        try:
            frozen = await prepare_message_content(
                self.client,
                self.room_id,
                content,
                provenance=UNRESTRICTED_OUTPUT,
                inline_only=True,
                room_encrypted=self.encrypted,
            )
        except READ_FAILURES as error:
            msg = "Matrix could not prepare the share."
            raise DeliveryUnavailableError(msg) from error
        if isinstance(frozen, MatrixDeliveryFailure):
            if frozen.kind == MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE:
                msg = "The complete share does not fit in one Matrix event. Shorten the draft and try again."
                raise ConflictError(msg)
            msg = "Matrix could not prepare the share."
            raise DeliveryUnavailableError(msg)
        return json.dumps(frozen)

    async def send(self, pin: DeliveryIntent, write_allowed: Callable[[], bool]) -> str | None:
        """Use the pinned wire identity and defer unreconciled outcomes to the queue."""
        client = self.client
        access_token = client.access_token

        def still_allowed() -> bool:
            return (
                write_allowed()
                and client.access_token == access_token
                and (client.user_id, client.device_id) == (pin.delivery_sender_id, pin.delivery_device_id)
            )

        if not access_token or not still_allowed():
            msg = "The share lease or posting device changed before transport."
            raise DefiniteDeliveryRefusalError(msg)

        put_attempts = 0

        def admit_put() -> bool:
            nonlocal put_attempts
            if not still_allowed():
                return False
            put_attempts += 1
            return True

        try:
            encrypted = await _live_encryption(client, self.room_id)
            if encrypted is not (pin.delivery_wire_event_type == "m.room.encrypted"):
                msg = "Matrix refused the share attempt."
                raise DefiniteDeliveryRefusalError(msg)
            # Pass only the transaction ID to the helper so it preserves this PUT-only scope.
            with client.scoped_room_send(
                self.room_id,
                pin.delivery_txn_id,
                admit_put,
                wire_event_type=pin.delivery_wire_event_type,
            ):
                result = await send_frozen_outcome(
                    client,
                    self.room_id,
                    FrozenContent(json.loads(pin.delivery_frozen_payload_json)),
                    operation=_OPERATION,
                    transaction_id=pin.delivery_txn_id,
                    transient_failure_recoverable=True,
                )
        except READ_FAILURES as error:
            if put_attempts:
                return None
            msg = "Matrix could not complete checks before sending the share."
            raise DefiniteDeliveryRefusalError(msg) from error
        if isinstance(result, DeliveredMatrixEvent):
            return result.event_id
        # A late rejection cannot disprove delivery by an earlier PUT in the retry loop.
        if put_attempts == 0 or (
            put_attempts == 1 and result.status is not None and 400 <= result.status < 500 and result.status != 408
        ):
            msg = "Matrix refused the share attempt."
            raise DefiniteDeliveryRefusalError(msg)
        return None


@dataclass(frozen=True)
class MatrixSharingAccess:
    """Shared Matrix runtime adapter used by the client router and the toolkit."""

    paths: RuntimePaths
    poster: Callable[[str, tuple[str | None, str] | None], AgentBot | None]
    members: Callable[[str], Awaitable[Collection[str] | None]] | None = None
    state: Callable[[str], Awaitable[RoomStateSnapshot | None]] | None = None
    source_client: nio.AsyncClient | None = None

    async def source_encryption(self, room_id: str | None, aliases: AbstractSet[str]) -> bool | None:
        """Check live source encryption only for a joined requester."""
        if room_id is None:
            return False
        poster = self.poster(room_id, None) if self.source_client is None else None
        client = self.source_client if poster is None else poster.client
        if client is None:
            return None
        try:
            live = await (get_room_members(client, room_id) if self.members is None else self.members(room_id))
            if live is None or not aliases & set(live):
                return None
            outcome = await _live_encryption(client, room_id)
        except (*READ_FAILURES, DeliveryUnavailableError):
            return None
        if isinstance(outcome, MatrixDeliveryFailure):
            # The guard only runs for known encrypted rooms. A draft need not be decrypted from its source.
            return True if outcome.kind == MatrixDeliveryFailureKind.ENCRYPTION_GUARD else None
        return outcome

    @asynccontextmanager
    async def target(
        self,
        room_id: str,
        aliases: AbstractSet[str],
        sender: tuple[str, str] | None = None,
    ) -> AsyncIterator[_MatrixRoom]:
        """Join live power and membership checks to the fenced poster used for delivery."""
        try:
            contact = await run_blocking_until_complete(
                partial(is_contact_room, self.paths, room_id, include_unaccepted_inbound=False),
            )
        except (OSError, ValueError) as error:
            msg = "Target contact room status is unavailable."
            raise DeliveryUnavailableError(msg) from error
        if contact:
            msg = "Sharing into contact rooms is not allowed."
            raise ForbiddenError(msg)
        poster = self.poster(room_id, sender)
        if poster is None:
            msg = "The pinned Matrix sender is unavailable." if sender else "No Matrix room poster is available."
            raise DeliveryUnavailableError(msg)
        try:
            async with poster.new_work_admission_fence():
                client = poster.client
                if (
                    not isinstance(client, MindRoomAsyncClient)
                    or not client.device_id
                    or not client.user_id
                    or not client.access_token
                ):
                    msg = "The room poster has no authenticated Matrix device with a transport fence."
                    raise DeliveryUnavailableError(msg)
                user_id, device_id = client.user_id, client.device_id
                if sender is not None and sender != (user_id, device_id):
                    msg = "The pinned Matrix sender is unavailable."
                    raise DeliveryUnavailableError(msg)
                encrypted = await self._authorize(room_id, aliases, client)
                yield _MatrixRoom(room_id, client, user_id, device_id, encrypted)
        except ResponseAdmissionRefusedError as error:
            msg = "The room poster is not accepting new work."
            raise DeliveryUnavailableError(msg) from error

    async def _authorize(self, room_id: str, aliases: AbstractSet[str], client: nio.AsyncClient) -> bool:
        try:
            live = await (get_room_members(client, room_id) if self.members is None else self.members(room_id))
            if live is None:
                msg = "Live target membership is unavailable."
                raise DeliveryUnavailableError(msg)
            joined = aliases & set(live)
            if not joined:
                msg = "You are not joined to the target room."
                raise ForbiddenError(msg)
            state = await (read_room_state(client, room_id) if self.state is None else self.state(room_id))
            if state is None or state.room_id != room_id or ("m.room.create", "") not in state.events:
                msg = "Live target room power is unavailable."
                raise DeliveryUnavailableError(msg)
            encrypted = await _live_encryption(client, room_id)
        except READ_FAILURES as error:
            msg = "Live target room checks could not complete."
            raise DeliveryUnavailableError(msg) from error
        if isinstance(encrypted, MatrixDeliveryFailure) or (
            not encrypted and ("m.room.encryption", "") in state.events
        ):
            msg = "Target room encryption could not be verified for delivery."
            raise DeliveryUnavailableError(msg)
        # The full m.room.create snapshot derives privileged creators using room_power.privileged_creators.
        powers = state.events.get(("m.room.power_levels", ""), {})
        event_types = ("m.room.message", "m.room.encrypted") if encrypted else ("m.room.message",)
        levels = tuple(send_power_level(powers, event_type) for event_type in event_types)
        if not any(
            state.events.get(("m.room.member", alias), {}).get("membership") == "join"
            and all(level is not None and user_power_level(powers, alias, state.creators) >= level for level in levels)
            for alias in joined
        ):
            msg = "You are not allowed to send messages to the target room."
            raise ForbiddenError(msg)
        return encrypted
