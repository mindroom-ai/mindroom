"""Check that durable sync never writes decrypted Olm HTTP envelopes."""

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING
from uuid import uuid4

import nio
import pytest
from nio.crypto import OlmDevice
from nio.durable import open_durable_sync

from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.http_protocol import HTTP_REQUEST_TYPE
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.matrix.http_receiver_support import BOT_ID, USER_ID, mxc_request
from tests.matrix.http_wire_fixtures import MXC_BODY, POST_REQUEST

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.asyncio
async def test_durable_ingress_keeps_inline_audio_and_mxc_keys_out_of_sqlite(tmp_path: Path) -> None:
    """Run real Olm decryption and commit SQLite before offering the clear RPCs to the volatile handler."""
    client = MindRoomAsyncClient("https://example.org", BOT_ID, device_id="BOT")
    client.user_id = BOT_ID
    client.access_token = "test"  # noqa: S105
    durable = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path)
    skip_crypto_maintenance(durable)
    sender = nio.AsyncClient("https://example.org", USER_ID, device_id="CHAT", store_path=str(tmp_path))
    sender.restore_login(USER_ID, "CHAT", "test")
    assert sender.olm is not None
    assert client.olm is not None
    assert client.store is not None
    typed_events: list[nio.AuthenticatedToDeviceEvent] = []
    client.on_matrix_http_event = typed_events.append
    inline = base64.b64encode(b"synthetic microphone bytes unique to this test").decode()
    requests = [
        {**POST_REQUEST, "path": "/api/dictation/v1/transcribe", "body_b64": inline},
        mxc_request(path="/api/call-transcripts/v1/calls/call-1/speech"),
    ]
    try:
        with durable._outbound.transaction():
            client.olm.account.generate_one_time_keys(1)
            client.olm.save_account()
            device = OlmDevice(USER_ID, "CHAT", sender.olm.account.identity_keys)
            client.olm.device_store.add(device)
            client.store.save_device_keys({USER_ID: {"CHAT": device}})
        recipient = OlmDevice(BOT_ID, "BOT", client.olm.account.identity_keys)
        key = next(iter(client.olm.account.one_time_keys["curve25519"].values()))
        session = sender.olm.create_session(key, recipient.curve25519)
        events = [
            {
                "type": "m.room.encrypted",
                "sender": USER_ID,
                "content": sender.olm._olm_encrypt(session, recipient, HTTP_REQUEST_TYPE, request),
            }
            for request in requests
        ]
        await durable._capture_response(json.dumps({"next_batch": "s1", "to_device": {"events": events}}).encode())
        assert typed_events == []  # application delivery is deferred out of the transaction
        batch = await durable.next_batch()
        assert batch is not None
        assert batch.completes_sync
        assert not batch.records
        await asyncio.sleep(0)
        assert [event.source["content"] for event in typed_events] == requests
    finally:
        await durable.close()
        await client.close()
        await sender.close()

    for path in tmp_path.iterdir():
        if path.is_file():
            stored = path.read_bytes()
            assert inline.encode() not in stored
            assert MXC_BODY["key"]["k"].encode() not in stored
