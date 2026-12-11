"""Check that durable sync never writes decrypted Olm HTTP envelopes."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from contextlib import nullcontext
from threading import Event
from typing import TYPE_CHECKING
from unittest.mock import Mock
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


def _hold_wal_fsync(monkeypatch: pytest.MonkeyPatch, wal_fd: int, release: Event, *, fail: bool) -> asyncio.Event:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    fsync = os.fsync

    def hold(fd: int) -> None:
        if fd == wal_fd:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(10), "test did not release WAL fsync"
            if fail:
                msg = "WAL writeback failed"
                raise OSError(msg)
        fsync(fd)

    monkeypatch.setattr(os, "fsync", hold)
    return started


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["deliver", "fsync-error", "durable-close", "client-close", "rollback"])
async def test_durable_ingress_keeps_inline_audio_and_mxc_keys_out_of_sqlite(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """Real Olm envelopes stay volatile and are delivered FIFO only after WAL fsync succeeds."""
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
        {**POST_REQUEST, "path": "/api/follow-up"},
    ]
    release = Event()
    unhandled = Mock()
    monkeypatch.setattr(asyncio.get_running_loop(), "call_exception_handler", unhandled)

    async def capture(cursor: str, events: list[dict]) -> None:
        await durable._capture_response(json.dumps({"next_batch": cursor, "to_device": {"events": events}}).encode())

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
        wal = durable._store._wal
        assert wal._fd is not None
        started = _hold_wal_fsync(monkeypatch, wal._fd, release, fail=outcome == "fsync-error")
        if outcome == "rollback":
            monkeypatch.setattr(durable, "_complete_input", Mock(side_effect=RuntimeError("abort capture")))
        with pytest.raises(RuntimeError, match="abort capture") if outcome == "rollback" else nullcontext():
            await capture("s1", events[:2])
        assert typed_events == []  # application delivery is deferred out of the transaction
        if outcome != "rollback":
            wal.flush()
            await asyncio.wait_for(started.wait(), timeout=5)
            assert typed_events == []  # a committed but unsynced Olm ratchet isn't enough
        if outcome == "deliver":
            await capture("s2", events[2:])
            assert typed_events == []
            delivery = client._matrix_http_delivery
            assert delivery is not None
            release.set()
            batch = await durable.next_batch()
            assert batch is not None
            assert batch.completes_sync
            assert not batch.records
            await delivery
        elif outcome == "fsync-error":
            release.set()
            with pytest.raises(OSError, match="WAL writeback failed"):
                await durable.next_batch()
        elif outcome == "durable-close":
            closing = asyncio.create_task(durable.close())
            await asyncio.sleep(0)
            assert durable.closing
            release.set()
            await closing
        elif outcome == "client-close":
            await client.close()
            release.set()
            await durable._make_durable()
        await asyncio.sleep(0)
        assert [event.source["content"] for event in typed_events] == (requests if outcome == "deliver" else [])
        assert durable.poisoned is (outcome in {"fsync-error", "rollback"})
        assert client._matrix_http_delivery is None
        unhandled.assert_not_called()
    finally:
        release.set()
        await durable.close()
        await client.close()
        await sender.close()

    for path in tmp_path.iterdir():
        if path.is_file():
            stored = path.read_bytes()
            assert inline.encode() not in stored
            assert MXC_BODY["key"]["k"].encode() not in stored
