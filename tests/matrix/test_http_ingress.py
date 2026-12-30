"""Check that durable sync never writes decrypted Olm HTTP envelopes."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sqlite3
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
from mindroom.matrix.http_protocol import HTTP_HELLO_REQUEST_TYPE, HTTP_REQUEST_TYPE
from tests.durable_sync_helpers import skip_crypto_maintenance
from tests.matrix.http_receiver_support import BOT_ID, USER_ID, mxc_request
from tests.matrix.http_wire_fixtures import HELLO_AGENT, MXC_BODY, POST_REQUEST

if TYPE_CHECKING:
    from pathlib import Path

    from nio.durable import DurableSync


def _hold_sqlite_commit(
    monkeypatch: pytest.MonkeyPatch,
    durable: DurableSync,
    release: Event,
    *,
    fail: bool,
) -> asyncio.Event:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    writer = durable._store._writer
    commit = writer._commit

    def hold(connection: sqlite3.Connection) -> None:
        loop.call_soon_threadsafe(started.set)
        assert release.wait(10), "test did not release SQLite commit"
        if fail:
            msg = "SQLite commit failed"
            raise sqlite3.OperationalError(msg)
        commit(connection)

    monkeypatch.setattr(writer, "_commit", hold)
    return started


def _assert_no_cleartext(directory: Path, *secrets: str) -> None:
    for path in directory.iterdir():
        if path.is_file():
            stored = path.read_bytes()
            assert all(secret.encode() not in stored for secret in secrets), path.name


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["deliver", "commit-error", "durable-close", "client-close", "rollback"])
async def test_durable_ingress_keeps_audio_mxc_keys_and_secret_answers_out_of_sqlite(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Real Olm envelopes stay volatile and are delivered FIFO only after SQLite commits."""
    caplog.set_level(logging.DEBUG, logger="nio")
    client = MindRoomAsyncClient("https://example.org", BOT_ID, device_id="BOT")
    client.user_id = BOT_ID
    client.access_token = "test"  # noqa: S105
    durable = open_durable_sync(client, consumer_id=uuid4(), store_path=tmp_path)
    skip_crypto_maintenance(durable)
    sender = nio.AsyncClient("https://example.org", USER_ID, device_id="CHAT", store_path=str(tmp_path))
    sender.restore_login(USER_ID, "CHAT", "test")
    assert sender.store is not None
    assert sender.olm is not None
    assert client.olm is not None
    assert client.store is not None
    typed_events: list[nio.AuthenticatedToDeviceEvent] = []
    client.on_matrix_http_event = typed_events.append
    inline = base64.b64encode(b"synthetic microphone bytes unique to this test").decode()
    card_canary = "synthetic secret answer for durable ingress"
    secret_body = base64.b64encode(json.dumps({"secret": card_canary}).encode()).decode()
    requests = [
        {**POST_REQUEST, "path": "/api/dictation/v1/transcribe", "body_b64": inline},
        mxc_request(path="/api/call-transcripts/v1/calls/call-1/speech"),
        {**POST_REQUEST, "path": "/api/rooms/%21room1%3Aexample.org/secret-requests/card", "body_b64": secret_body},
        {**POST_REQUEST, "path": "/api/follow-up"},
    ]
    cancel_type, cancel_id = "io.mindroom.http.cancel", "cancel-request-canary"
    envelopes = [
        (HTTP_HELLO_REQUEST_TYPE, HELLO_AGENT),
        *((HTTP_REQUEST_TYPE, request) for request in requests[:-1]),
        (cancel_type, {"v": 1, "request_id": cancel_id}),
        (HTTP_REQUEST_TYPE, requests[-1]),
    ]
    canaries = (inline, MXC_BODY["key"]["k"], card_canary, secret_body, cancel_id)
    release = Event()
    capturing = closing = None
    unhandled = Mock()
    monkeypatch.setattr(asyncio.get_running_loop(), "call_exception_handler", unhandled)

    async def capture(cursor: str, events: list[dict]) -> None:
        await durable._capture_response(json.dumps({"next_batch": cursor, "to_device": {"events": events}}).encode())

    async def ack_completion() -> None:
        batch = await durable.next_batch()
        assert batch is not None
        assert batch.completes_sync
        assert not batch.records
        await durable.ack(batch)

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
                "content": sender.olm._olm_encrypt(session, recipient, event_type, content),
            }
            for event_type, content in envelopes
        ]
        if outcome == "rollback":
            monkeypatch.setattr(durable, "_complete_input", Mock(side_effect=RuntimeError("abort capture")))
            with pytest.raises(RuntimeError, match="abort capture"):
                await capture("s1", events[:-1])
            await asyncio.sleep(0)  # let the delivery task observe the rollback
        else:
            started = _hold_sqlite_commit(monkeypatch, durable, release, fail=outcome == "commit-error")
            capturing = asyncio.create_task(capture("s1", events[:-1]))
            await asyncio.wait_for(started.wait(), timeout=5)
            delivery = client._matrix_http_delivery
            assert delivery is not None
            assert not delivery.done()
            assert not capturing.done()
            assert typed_events == []  # decrypted, but the Olm ratchet isn't durable yet
            if outcome == "durable-close":
                closing = asyncio.create_task(durable.close())
                await asyncio.sleep(0)
                assert durable.closing
                assert not closing.done()
            elif outcome == "client-close":
                await client.close()
                assert delivery.cancelled()
            release.set()
            expected = (
                pytest.raises(sqlite3.OperationalError, match="SQLite commit failed")
                if outcome == "commit-error"
                else nullcontext()
            )
            with expected:
                await capturing
            if outcome != "client-close":
                await delivery  # the RPC task must not propagate the capture's failure
            if closing is not None:
                await closing
        if outcome == "deliver":
            await ack_completion()
            assert [(event.type, event.source["content"]) for event in typed_events] == envelopes[:-1]
            # Captures are serialized; the follow-up starts after the first commit.
            await capture("s2", events[-1:])
            if (delivery := client._matrix_http_delivery) is not None:
                await delivery
            await ack_completion()
        assert [(event.type, event.source["content"]) for event in typed_events] == (
            envelopes if outcome == "deliver" else []
        )
        assert durable.poisoned is (outcome in {"commit-error", "rollback"})
        assert client._matrix_http_pending is None
        assert client._matrix_http_delivery is None
        _assert_no_cleartext(tmp_path, *canaries)  # includes any live SQLite WAL
    finally:
        release.set()
        await asyncio.gather(*(task for task in (capturing, closing) if task is not None), return_exceptions=True)
        await durable.close()
        await client.close()
        await sender.close()
        sender.store.database.close()

    unhandled.assert_not_called()
    _assert_no_cleartext(tmp_path, *canaries)
    assert all(value not in caplog.text for value in canaries)


def test_nio_olm_validation_logs_hold_only_generic_failure(caplog: pytest.LogCaptureFixture) -> None:
    """NIO's diagnostics can include payload fragments even before a request reaches the receiver."""
    logger = logging.getLogger("nio.crypto.log")
    logger.error("Error validating decrypted Olm event from @test:example.org: %s", "synthetic canary")
    assert [record.getMessage() for record in caplog.records] == ["Invalid decrypted Olm payload"]
