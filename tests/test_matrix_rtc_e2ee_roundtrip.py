"""Real Olm custom events use NIO identity evidence without app crypto overrides."""
# ruff: noqa: D103

from __future__ import annotations

import json
from uuid import uuid4

import nio
import pytest
from unpaddedbase64 import encode_base64

from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.olm_to_device import authenticated_sender_is_current, send_encrypted_to_device
from mindroom.matrix_rtc.screen_share import SCREEN_SHARE_EVENT, parse_screen_share
from tests.test_olm_to_device import RECIPIENT, SENDER, decrypt_peer_put, olm_transport, pin_for


@pytest.mark.asyncio
async def test_cold_screen_start_requires_fresh_olm_after_key_discovery() -> None:
    async with olm_transport() as (client, peer, requests, query):
        assert client.olm is not None
        assert peer.olm is not None
        publication = {"v": 1, "room_id": "!call:x", "share_id": str(uuid4()), "track_sid": "TR_test", "active": True}
        start = {**publication, "device_id": "CLOUD", "media_e2ee": False}
        received: list[nio.ToDeviceEvent] = []
        peer.add_to_device_callback(received.append, nio.ToDeviceEvent)

        async def send_start(batch: str) -> None:
            await send_encrypted_to_device(client, pin_for(peer), event_type=SCREEN_SHARE_EVENT, content=start)
            encrypted = requests[-1]["body"]["messages"][RECIPIENT]["DESKTOP"]
            event = {"type": "m.room.encrypted", "sender": SENDER, "content": encrypted}
            await peer.receive_response(
                nio.SyncResponse.from_dict({"next_batch": batch, "to_device": {"events": [event]}}),
            )

        await send_start("first")
        (first,) = received
        assert isinstance(first, nio.UnknownToDeviceEvent)
        assert not isinstance(first, nio.AuthenticatedToDeviceEvent)
        assert SENDER in peer.olm.users_for_key_query

        peer.homeserver = client.homeserver
        query["device_keys"] = {
            SENDER: {"CLOUD": client.olm.share_keys()["device_keys"]},
            RECIPIENT: {"DESKTOP": peer.olm.share_keys()["device_keys"]},
        }
        await peer.keys_query()
        assert received == [first]
        await send_start("retry")
        _, retry = received
        assert isinstance(retry, nio.AuthenticatedToDeviceEvent)
        assert authenticated_sender_is_current(peer, retry)
        assert retry.type == SCREEN_SHARE_EVENT
        parsed = parse_screen_share(retry.source["content"], retry.sender, retry.authenticated_sender.device_id)
        assert parsed is not None
        share, active, media_e2ee, parent_key_index = parsed
        assert active is True
        assert media_e2ee is False
        assert parent_key_index is None

        await send_encrypted_to_device(
            peer,
            pin_for(client),
            event_type="io.mindroom.screen_share_ack.v1",
            content=share.ack_content("DESKTOP", active=True),
        )
        ack = await decrypt_peer_put(peer, client, requests[-1])
        assert ack.authenticated_sender.device_id == "DESKTOP"
        assert ack.source["content"] == {**publication, "device_id": "DESKTOP"}


@pytest.mark.asyncio
async def test_custom_envelope_may_omit_sender_device_but_keeps_signing_identity() -> None:
    async with olm_transport() as (client, peer, _, _):
        assert client.olm is not None
        assert peer.olm is not None
        await send_encrypted_to_device(
            client,
            PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"]),
            event_type="org.example.setup",
            content={},
        )
        await peer.receive_response(
            nio.KeysQueryResponse(
                {SENDER: {"CLOUD": client.olm.share_keys()["device_keys"]}},
                {},
            ),
        )
        session = client.olm.session_store.get(peer.olm.account.identity_keys["curve25519"])
        assert session is not None
        payload = {
            "sender": SENDER,
            "keys": {"ed25519": client.olm.account.identity_keys["ed25519"]},
            "recipient": RECIPIENT,
            "recipient_keys": {"ed25519": peer.olm.account.identity_keys["ed25519"]},
            "type": "org.example.custom",
            "content": {"value": "hello"},
        }
        encrypted = session.encrypt(json.dumps(payload))
        message_type, ciphertext = encrypted.to_parts()
        source = {
            "type": "m.room.encrypted",
            "sender": SENDER,
            "content": {
                "algorithm": "m.olm.v1.curve25519-aes-sha2",
                "sender_key": client.olm.account.identity_keys["curve25519"],
                "ciphertext": {
                    peer.olm.account.identity_keys["curve25519"]: {
                        "type": message_type,
                        "body": encode_base64(ciphertext),
                    },
                },
            },
        }
        received = []
        peer.add_to_device_callback(received.append, nio.AuthenticatedToDeviceEvent)
        await peer.receive_response(
            nio.SyncResponse.from_dict(
                {
                    "next_batch": "next",
                    "to_device": {"events": [source]},
                },
            ),
        )
        assert len(received) == 1
        assert received[0].authenticated_sender.device_id == "CLOUD"
        assert received[0].source["content"] == {"value": "hello"}
