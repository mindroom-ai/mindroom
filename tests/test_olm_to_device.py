"""Public NIO transport integration and current pinned-sender authorization."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, call, patch
from uuid import uuid4

import nio
import pytest
from aiohttp import web
from nio.crypto import OlmDevice
from nio.durable import DurableSyncConfig, open_durable_sync
from nio.store import SqliteMemoryStore

from mindroom.desktop.session import (
    DesktopMatrixSession,
    DesktopSessionError,
    _desktop_transport_binding_path,
    _open_owned_session,
    open_desktop_client,
)
from mindroom.matrix.client_session import MindRoomAsyncClient
from mindroom.matrix.device_identity import PinnedMatrixDevice
from mindroom.matrix.olm_to_device import (
    OlmToDeviceError,
    OlmToDeviceSendAbortedError,
    ToDeviceAdmission,
    ToDeviceDroppedError,
    authenticated_sender_matches,
    resolve_pinned_device,
    send_encrypted_to_device,
)
from tests.desktop_helpers import runtime_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path
    from uuid import UUID

    from aiohttp import ClientResponse

SENDER = "@cloud:example.org"
RECIPIENT = "@desktop:example.org"


@contextmanager
def _cancel_before_put(client: nio.AsyncClient) -> Iterator[None]:
    send = client.send

    async def stop(method: str, path: str, *args: object, **kwargs: object) -> ClientResponse:
        if method == "PUT":
            raise asyncio.CancelledError
        return await send(method, path, *args, **kwargs)

    with patch.object(client, "send", stop):
        yield


def _to_device_puts(requests: list[dict]) -> list[dict]:
    return [request for request in requests if "/sendToDevice/" in request["path"]]


@pytest.mark.parametrize(
    ("failure", "elapsed_in_queue", "expected"),
    [
        pytest.param(None, 0.0, call.answered(4, 20.0), id="success"),
        pytest.param(ToDeviceDroppedError(reason="denied"), 0.0, call.dropped("denied", 20.0), id="declined"),
        pytest.param(None, 12.0, call.dropped("timeout", 20.0), id="expired-in-queue"),
        pytest.param(TimeoutError(), 0.0, call.error(TimeoutError, 20.0), id="inner-timeout"),
        pytest.param(RuntimeError(), 0.0, call.error(RuntimeError, 20.0), id="error"),
        pytest.param(asyncio.CancelledError(), 0.0, call.dropped("cancelled", 20.0), id="cancelled"),
    ],
)
@pytest.mark.asyncio
async def test_run_admitted_reports_one_outcome_and_releases_slot(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException | None,
    elapsed_in_queue: float,
    expected: tuple[object, ...],
) -> None:
    now = 20.0
    monkeypatch.setattr("mindroom.matrix.olm_to_device.time", SimpleNamespace(monotonic=lambda: now))
    admission = ToDeviceAdmission[str](
        window_seconds=12.0,
        max_in_flight=1,
        max_user_in_flight=1,
        max_user_requests=1,
        max_rate_users=1,
    )
    target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", "fingerprint")
    key = (target.user_id, target.device_id, "request")
    assert admission.reserve(key, target) is None
    now += elapsed_in_queue

    handler = AsyncMock(return_value=4, side_effect=failure)
    logs = Mock()
    run = partial(
        admission.run_admitted,
        key,
        handler,
        on_answered=logs.answered,
        on_drop=logs.dropped,
        on_error=lambda exc, received: logs.error(type(exc), received),
    )
    with pytest.raises(asyncio.CancelledError) if isinstance(failure, asyncio.CancelledError) else nullcontext():
        await run()
    assert not admission.active
    await run()  # The key is no longer admitted: no work or outcome callback.
    if elapsed_in_queue >= admission.window_seconds:
        handler.assert_not_called()
    else:
        handler.assert_awaited_once_with(target)
    assert logs.mock_calls == [expected]


@pytest.mark.asyncio
async def test_catalog_transport_preserves_unverified_device_trust() -> None:
    """An authenticated request permits a private reply without granting device trust."""
    async with olm_transport() as (client, peer, requests, _):
        assert client.olm is not None
        assert peer.olm is not None
        target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        await send_encrypted_to_device(client, target, event_type="io.mindroom.test", content={})
        assert not client.olm.device_store[RECIPIENT]["DESKTOP"].verified
        messages = requests[-1]["body"]["messages"]
        assert set(messages) == {RECIPIENT}
        assert set(messages[RECIPIENT]) == {"DESKTOP"}


@pytest.mark.parametrize("user_id", ["@:", "@:example.org", "@desktop:"])
def test_pinned_matrix_device_rejects_empty_user_id_components(user_id: str) -> None:
    with pytest.raises(ValueError, match="@user:server"):
        PinnedMatrixDevice(user_id, "DESKTOP", "fingerprint")


@asynccontextmanager
async def olm_transport(
    *,
    sender: str = SENDER,
    recipient: str = RECIPIENT,
    durable_path: Path | None = None,
    consumer_id: UUID | None = None,
    on_request: Callable[[str], web.Response | None] | None = None,
) -> AsyncIterator[tuple[MindRoomAsyncClient, nio.AsyncClient, list[dict], dict]]:
    """Exercise public nio calls against actual signed keys and local HTTP."""
    requests: list[dict] = []
    query_override: dict = {}
    config = nio.AsyncClientConfig(store=SqliteMemoryStore)
    peer = MindRoomAsyncClient("https://unused.invalid", recipient, "DESKTOP", config=config)
    peer.restore_login(recipient, "DESKTOP", "test-token")
    assert peer.olm is not None
    peer_keys = peer.olm.share_keys()
    one_time_keys = iter(peer_keys["one_time_keys"].items())

    async def handle(request: web.Request) -> web.Response:
        body = await request.json()
        requests.append({"path": request.path, "body": body})
        if on_request is not None and (response := on_request(request.path)) is not None:
            return response
        if request.path.endswith("/keys/query"):
            return web.json_response(
                query_override or {"device_keys": {recipient: {"DESKTOP": peer_keys["device_keys"]}}},
            )
        if request.path.endswith("/keys/claim"):
            key = dict([next(one_time_keys)])
            return web.json_response({"one_time_keys": {recipient: {"DESKTOP": key}}})
        if request.path.endswith("/keys/upload"):
            return web.json_response({"one_time_key_counts": {"signed_curve25519": len(body["one_time_keys"])}})
        assert "/sendToDevice/m.room.encrypted/" in request.path
        return web.json_response({})

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    assert site._server is not None
    port = site._server.sockets[0].getsockname()[1]
    homeserver = f"http://127.0.0.1:{port}"
    source = None
    if durable_path is None:
        client = MindRoomAsyncClient(homeserver, sender, "CLOUD", config=config)
        client.restore_login(sender, "CLOUD", "test-token")
    else:
        client = MindRoomAsyncClient(homeserver, sender, "CLOUD")
        client.user_id, client.access_token = sender, "test-token"
        source = open_durable_sync(
            client,
            consumer_id=consumer_id or uuid4(),
            store_path=durable_path,
            config=DurableSyncConfig(to_device_only=True),
        )
    try:
        yield client, peer, requests, query_override
    finally:
        if source is not None:
            await source.close()
        elif client.store is not None:
            client.store.database.close()
        await client.close()
        await peer.close()
        assert peer.store is not None
        peer.store.database.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_first_contact_public_transport_delivers_authenticated_custom_event() -> None:
    async with olm_transport() as (client, peer, requests, _):
        assert client.olm is not None
        assert peer.olm is not None
        target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        await peer.receive_response(
            nio.KeysQueryResponse({SENDER: {"CLOUD": client.olm.share_keys()["device_keys"]}}, {}),
        )
        await send_encrypted_to_device(client, target, event_type="io.mindroom.test", content={"secret": "value"})
        assert [item["path"].rsplit("/", 2)[-2:] for item in requests[:2]] == [["keys", "query"], ["keys", "claim"]]
        encrypted = requests[-1]["body"]["messages"][RECIPIENT]["DESKTOP"]
        assert "secret" not in str(encrypted)
        event = nio.ToDeviceEvent.parse_event({"type": "m.room.encrypted", "sender": SENDER, "content": encrypted})
        assert isinstance(event, nio.OlmEvent)
        received: list[nio.AuthenticatedToDeviceEvent] = []
        peer.add_to_device_callback(received.append, nio.AuthenticatedToDeviceEvent)
        await peer.receive_response(
            nio.SyncResponse.from_dict({"next_batch": "s1", "to_device": {"events": [event.source]}}),
        )
        assert len(received) == 1
        decrypted = received[0]
        assert isinstance(decrypted, nio.AuthenticatedToDeviceEvent)
        assert decrypted.source["content"] == {"secret": "value"}
        assert decrypted.authenticated_sender.device_id == "CLOUD"
        assert not client.olm.device_store[RECIPIENT]["DESKTOP"].verified


@pytest.mark.asyncio
async def test_public_transport_pin_mismatch_has_application_error() -> None:
    async with olm_transport() as (client, _, requests, _):
        with pytest.raises(OlmToDeviceError, match="pin"):
            await send_encrypted_to_device(
                client,
                PinnedMatrixDevice(RECIPIENT, "DESKTOP", "wrong"),
                event_type="io.mindroom.test",
                content={},
            )
        assert len(requests) == 1
        assert requests[0]["path"].endswith("/keys/query")


@pytest.mark.asyncio
async def test_previous_http_attempt_does_not_wedge_ordinary_sends_after_revocation() -> None:
    """Aborting a stale retained PUT lets a different controller receive its reply."""
    allowed = True
    other_user = "@other:example.org"
    other_keys: dict = {}

    def reject_first_put(path: str) -> web.Response | None:
        nonlocal allowed
        if "/sendToDevice/" in path and allowed:
            allowed = False
            return web.json_response({"errcode": "M_UNKNOWN", "error": "test refusal"}, status=400)
        if other_keys and path.endswith("/keys/query"):
            return web.json_response({"device_keys": {other_user: {"OTHER": other_keys["device_keys"]}}})
        if other_keys and path.endswith("/keys/claim"):
            return web.json_response({"one_time_keys": {other_user: {"OTHER": other_keys["one_time_keys"]}}})
        return None

    async with olm_transport(on_request=reject_first_put) as (client, peer, requests, _):
        assert peer.olm is not None
        target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        send = partial(send_encrypted_to_device, client, target, event_type="io.mindroom.test")
        with pytest.raises(OlmToDeviceError, match="delivery failed"):
            await send(content={"first": True}, authorize=lambda: allowed)
        assert client._pending_encrypted_to_device is not None
        with pytest.raises(OlmToDeviceSendAbortedError):
            await send(content={}, authorize=lambda: True)
        assert len(_to_device_puts(requests)) == 1
        assert client._pending_encrypted_to_device is None

        other = nio.AsyncClient(client.homeserver, other_user, "OTHER", config=client.config)
        other.restore_login(other_user, "OTHER", "test-token")
        assert other.olm is not None
        try:
            other_keys.update(other.olm.share_keys())
            pin = PinnedMatrixDevice(other_user, "OTHER", other.olm.account.identity_keys["ed25519"])
            await send_encrypted_to_device(
                client,
                pin,
                event_type="io.mindroom.test",
                content={},
                authorize=lambda: True,
            )
            assert len(_to_device_puts(requests)) == 2
            assert set(requests[-1]["body"]["messages"][other_user]) == {"OTHER"}
        finally:
            other.store.database.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", ["pin-verification", "maintenance", "fresh-send"])
async def test_abandoned_scoped_put_is_retired_when_durable_client_reopens(tmp_path: Path, drain: str) -> None:
    """Startup, live verification and maintenance can drain ciphertext without sending it."""
    path = tmp_path / "crypto"
    consumer_id = uuid4()
    async with olm_transport(durable_path=path, consumer_id=consumer_id) as (client, peer, requests, _):
        assert peer.olm is not None
        target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        with _cancel_before_put(client), pytest.raises(asyncio.CancelledError):
            await send_encrypted_to_device(
                client,
                target,
                event_type="io.mindroom.test",
                content={},
                authorize=lambda: True,
            )
        source = client._durable_session
        assert source is not None
        pending = source._crypto._pending()
        assert pending is not None
        old_path = pending[0].path
        await source.close()

        restored = MindRoomAsyncClient(client.homeserver, SENDER, "CLOUD")
        restored.user_id, restored.access_token = SENDER, "test-token"
        reopened = open_durable_sync(restored, consumer_id=consumer_id, store_path=path, config=source.config)
        try:
            if drain == "pin-verification":
                assert (await resolve_pinned_device(restored, target)).ed25519 == target.ed25519
            elif drain == "maintenance":
                await reopened._outbound.maintain()
            await send_encrypted_to_device(
                restored,
                target,
                event_type="io.mindroom.test",
                content={},
                authorize=lambda: True,
            )
            (put,) = _to_device_puts(requests)
            assert put["path"] != old_path
            assert reopened._crypto._pending() is None
        finally:
            await reopened.close()
            await restored.close()


@pytest.mark.asyncio
async def test_open_desktop_client_retires_legacy_ciphertext_before_standalone_pairing(tmp_path: Path) -> None:
    """Opening the Desktop store must fence legacy ciphertext even without an active bridge."""
    async with olm_transport() as (client, peer, requests, _):
        assert peer.olm is not None
        target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        saved = DesktopMatrixSession(client.homeserver, SENDER, "CLOUD", "test-token")
        paths = runtime_paths(tmp_path)
        owner = await _open_owned_session(saved, runtime_paths=paths, allow_create=True)
        try:
            with _cancel_before_put(owner.client), pytest.raises(asyncio.CancelledError):
                await send_encrypted_to_device(owner.client, target, event_type="io.mindroom.test", content={})
            pending = owner.source._crypto._pending()
            assert pending is not None
            legacy_tx = pending[0].request_id
            assert not legacy_tx.startswith("mindroom-scoped-")
        finally:
            await owner.close()

        binding_path = _desktop_transport_binding_path(paths, saved)
        binding = binding_path.read_text()
        binding_path.write_text(json.dumps(json.loads(binding) | {"stream_id": str(uuid4())}))
        with pytest.raises(DesktopSessionError, match="different durable stream"):
            await open_desktop_client(saved, paths)
        assert not _to_device_puts(requests)

        # On the next valid open, the matching request must still be present just before retirement.
        binding_path.write_text(binding)
        retire = MindRoomAsyncClient.retire_pending_encrypted_to_device

        def retire_original(client: MindRoomAsyncClient) -> None:
            assert client._durable_session is not None
            pending_request = client._durable_session._crypto._pending()
            assert pending_request is not None
            assert pending_request[0].request_id == legacy_tx
            retire(client)

        with patch.object(MindRoomAsyncClient, "retire_pending_encrypted_to_device", retire_original):
            reopened = await open_desktop_client(saved, paths)
        try:
            assert reopened.source._crypto._pending() is None
            assert (await resolve_pinned_device(reopened.client, target)).ed25519 == target.ed25519
            assert not _to_device_puts(requests)
            await send_encrypted_to_device(reopened.client, target, event_type="io.mindroom.test", content={"fresh": 1})
            (put,) = _to_device_puts(requests)
            assert not put["path"].endswith(f"/{legacy_tx}")
        finally:
            await reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("durable", [False, True], ids=["ordinary", "durable"])
@pytest.mark.parametrize("strip", [False, True], ids=["unchanged", "rescoped"])
async def test_scoped_retry_uses_one_put_for_current_content(tmp_path: Path, durable: bool, strip: bool) -> None:
    """An unchanged retry is idempotent; a rescoped retry cannot replay the old ciphertext."""
    failed = False

    def fail_first_put(path: str) -> web.Response | None:
        nonlocal failed
        if "/sendToDevice/" in path and not failed:
            failed = True
            # Durable nio internally retries 5xx, so force one return to the application journal there.
            return web.json_response({"errcode": "M_UNKNOWN"}, status=400 if durable else 503)
        return None

    path = tmp_path / "crypto" if durable else None
    async with olm_transport(durable_path=path, on_request=fail_first_put) as (client, peer, requests, _):
        assert peer.olm is not None
        pin = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        send = partial(
            send_encrypted_to_device,
            client,
            pin,
            event_type="io.mindroom.test",
            delivery_key="journal-id",
            authorize=lambda: True,
        )
        with pytest.raises(OlmToDeviceError, match="delivery failed"):
            await send(content={"text": "receipt", "screenshot": "test screenshot"})
        content = {"text": "receipt"} if strip else {"screenshot": "test screenshot", "text": "receipt"}
        if strip and not durable:
            with pytest.raises(OlmToDeviceSendAbortedError):
                await send(content=content)
        await send(content=content)
        first, retry = _to_device_puts(requests)
        assert (first["path"] != retry["path"]) is strip
        assert (first["body"] != retry["body"]) is strip


@pytest.mark.asyncio
async def test_resolve_pinned_device_rejects_missing_fresh_identity() -> None:
    async with olm_transport() as (client, peer, _, query_override):
        assert peer.olm is not None
        target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", peer.olm.account.identity_keys["ed25519"])
        await resolve_pinned_device(client, target)
        query_override.update({"device_keys": {}, "failures": {"example.org": {}}})
        with pytest.raises(OlmToDeviceError):
            await resolve_pinned_device(client, target)


@pytest.mark.parametrize("change", [None, "sender", "device", "fingerprint", "curve", "deleted", "blacklisted"])
def test_authenticated_sender_requires_captured_identity_and_current_authority(change: str | None) -> None:
    config = nio.AsyncClientConfig(store=SqliteMemoryStore)
    client = nio.AsyncClient("https://unused.invalid", SENDER, "CLOUD", config=config)
    client.restore_login(SENDER, "CLOUD", "test-token")
    assert client.olm is not None
    device = OlmDevice(RECIPIENT, "DESKTOP", {"curve25519": "curve", "ed25519": "signing"})
    client.olm.device_store.add(device)
    client.olm.store.save_device_keys({RECIPIENT: {"DESKTOP": device}})
    evidence = nio.AuthenticatedDevice(RECIPIENT, "DESKTOP", "curve", "signing")
    event = nio.AuthenticatedToDeviceEvent({}, RECIPIENT, "io.mindroom.test", evidence)
    target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", "signing")
    if change == "sender":
        event.sender = "@other:example.org"
    elif change == "device":
        event.authenticated_sender = replace(evidence, device_id="OTHER")
    elif change == "fingerprint":
        event.authenticated_sender = replace(evidence, ed25519="different")
    elif change == "curve":
        device.curve25519 = "rotated"
    elif change == "deleted":
        device.deleted = True
    elif change == "blacklisted":
        client.blacklist_device(device)
    try:
        assert authenticated_sender_matches(client, event, target) is (change is None)
    finally:
        client.store.database.close()
