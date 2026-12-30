"""Fake Matrix transport for the HTTP receiver tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.http_protocol import HTTP_REQUEST_TYPE, HTTP_RESPONSE_TYPE, MAX_MXC_BODY_BYTES
from mindroom.matrix.http_receiver import MatrixHttpReceiver
from tests.access_schema_support import joined_members_response
from tests.matrix.http_wire_fixtures import HELLO_RESPONSE, MXC_BODY, POST_REQUEST
from tests.test_model_catalog_receiver import known_devices

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.http_receiver import MatrixHttpTarget


ROOM_ID = "!room1:example.org"
USER_ID = "@alice:example.org"
BOT_ID = "@mindroom_code:example.org"
EPOCH = HELLO_RESPONSE["epoch"]
NOW = HELLO_RESPONSE["server_time_ms"]


@dataclass
class ReceiverBot:
    """A bot with its own crypto and callbacks, sharing the deployment target."""

    client: AsyncMock
    callback: Callable[[nio.AuthenticatedToDeviceEvent], asyncio.Task[None] | None]
    sender: str
    eligible: bool = True

    def schedule(
        self,
        raw: dict[str, object],
        kind: str = HTTP_REQUEST_TYPE,
        *,
        sender: str | None = None,
        device_id: str = "DEVICE",
    ) -> asyncio.Task[None] | None:
        """Offer an Olm-authenticated event before running any scheduled handlers."""
        sender = sender or self.sender
        event = nio.AuthenticatedToDeviceEvent(
            source={"content": raw},
            sender=sender,
            type=kind,
            authenticated_sender=nio.AuthenticatedDevice(sender, device_id, device_id, device_id),
        )
        return self.callback(event)

    async def receive(
        self,
        raw: dict[str, object],
        kind: str = HTTP_REQUEST_TYPE,
        *,
        sender: str | None = None,
    ) -> None:
        """Deliver an Olm-authenticated event and wait for any admitted handler."""
        if (task := self.schedule(raw, kind, sender=sender)) is not None:
            await task

    def reply(self, kind: str = HTTP_RESPONSE_TYPE) -> dict:
        """Return the latest encrypted reply and check that it targets the pinned device."""
        sent = self.client.encrypted_to_device.await_args
        assert sent.kwargs == {"recipient_ed25519": "DEVICE", "volatile": True}
        message = sent.args[0]
        assert message.recipient == self.sender
        assert message.recipient_device == "DEVICE"
        assert message.type == kind
        return message.content


def make_bot(
    target: MatrixHttpTarget,
    paths: RuntimePaths,
    *,
    user: str = USER_ID,
    bot_id: str = BOT_ID,
    start_task: Callable[[Coroutine[object, object, None]], asyncio.Task[None]] = asyncio.create_task,
) -> ReceiverBot:
    """Register a real receiver on a fake Matrix client."""
    client = AsyncMock(spec=MindRoomAsyncClient, user_id=bot_id, device_id="BOT", cross_signed_device_id="BOT")
    client.olm = known_devices(
        {
            user: ["DEVICE"],
            "@alice:other.org": ["DEVICE"],
            "@*:example.org": ["DEVICE"],
            "@mindroom_code:other.org": ["DEVICE"],
        },
    )
    client.rooms = {ROOM_ID: nio.MatrixRoom(ROOM_ID, bot_id)}
    client.joined_members.return_value = joined_members_response(ROOM_ID, user, bot_id)
    client.content_repository_config.return_value = nio.ContentRepositoryConfigResponse(upload_size=MAX_MXC_BODY_BYTES)
    callback = MatrixHttpReceiver(
        client=client,
        runtime_paths=paths,
        is_steward=lambda _room_id: False,
        answers_in_room=lambda room_id: room_id == ROOM_ID and bot.eligible,
        target_getter=lambda: target,
        start_task=start_task,
    ).receive
    bot = ReceiverBot(client, callback, user)
    return bot


async def unexpected_asgi(*_args: object) -> None:
    """Fail if a test that expects no dispatch reaches ASGI."""
    pytest.fail("ASGI must not run")


def mxc_request(**fields: object) -> dict:
    """Use the frozen attachment in place of the inline request body."""
    content = {**POST_REQUEST, "body_mxc": MXC_BODY, **fields}
    content.pop("body_b64")
    return content
