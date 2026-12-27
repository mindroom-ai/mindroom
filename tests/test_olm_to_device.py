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
from aiohttp import ClientRequest, ServerDisconnectedError, web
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
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
    from pathlib import Path

    from aiohttp import ClientResponse
    from aiohttp.connector import Connection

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


def wire_puts(requests: list[dict]) -> list[dict]:
    return [request for request in requests if "/sendToDevice/" in request["path"]]


def pin_for(client: nio.AsyncClient) -> PinnedMatrixDevice:
    assert client.olm is not None
    assert client.device_id is not None
    return PinnedMatrixDevice(client.user_id, client.device_id, client.olm.account.identity_keys["ed25519"])


def _refuse_first_put(status: int) -> Callable[[str], web.Response | None]:
    refused = False

    def refuse(path: str) -> web.Response | None:
        nonlocal refused
        if "/sendToDevice/" in path and not refused:
            refused = True
            return web.json_response({"errcode": "M_UNKNOWN"}, status=status)
        return None

    return refuse


async def decrypt_peer_put(
    client: nio.AsyncClient,
    peer: nio.AsyncClient,
    put: dict,
) -> nio.AuthenticatedToDeviceEvent:
    keys = client.olm.share_keys()["device_keys"]
    await peer.receive_response(nio.KeysQueryResponse({client.user_id: {client.device_id: keys}}, {}))
    encrypted = put["body"]["messages"][peer.user_id][peer.device_id]
    event = {"type": "m.room.encrypted", "sender": client.user_id, "content": encrypted}
    received: list[nio.AuthenticatedToDeviceEvent] = []
    peer.add_to_device_callback(received.append, nio.AuthenticatedToDeviceEvent)
    await peer.receive_response(nio.SyncResponse.from_dict({"next_batch": "s1", "to_device": {"events": [event]}}))
    (reply,) = received
    return reply


def _sender(client: nio.AsyncClient, target: PinnedMatrixDevice) -> partial[Awaitable[None]]:
    return partial(send_encrypted_to_device, client, target, event_type="io.mindroom.test")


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
@pytest.mark.parametrize("suppress_expired_duplicates", [False, True])
@pytest.mark.asyncio
async def test_run_admitted_reports_one_outcome_and_releases_slot(
    monkeypatch: pytest.MonkeyPatch,
    failure: BaseException | None,
    elapsed_in_queue: float,
    expected: tuple[object, ...],
    suppress_expired_duplicates: bool,
) -> None:
    now = 20.0
    monkeypatch.setattr("mindroom.matrix.olm_to_device.time", SimpleNamespace(monotonic=lambda: now))
    admission = ToDeviceAdmission[str](
        window_seconds=12.0,
        max_in_flight=1,
        max_user_in_flight=1,
        max_user_requests=2,
        max_rate_users=1,
        suppress_expired_duplicates=suppress_expired_duplicates,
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
    expired = elapsed_in_queue >= admission.window_seconds
    assert admission.reserve(key, target) == ("duplicate_expired" if expired and suppress_expired_duplicates else None)


@pytest.mark.parametrize("change", ["room", "thread", "signing_key"])
@pytest.mark.asyncio
async def test_expired_duplicate_retention_is_bounded_and_non_sliding(
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    now = 20.0
    monkeypatch.setattr("mindroom.matrix.olm_to_device.time", SimpleNamespace(monotonic=lambda: now))
    admission = ToDeviceAdmission[tuple[str, str, str]](
        window_seconds=12.0,
        max_in_flight=1,
        max_user_in_flight=1,
        max_user_requests=1,
        max_rate_users=1,
        suppress_expired_duplicates=True,
    )
    target = PinnedMatrixDevice(RECIPIENT, "DESKTOP", "fingerprint")
    key = (target.user_id, target.device_id, ("request", "!room", "$root"))
    expire = partial(admission.run_admitted, handler=AsyncMock(), on_drop=Mock(), on_error=Mock())
    assert admission.reserve(key, target) is None
    now = 34.0  # The queue was drained late: retain from observation, not the nominal deadline at 32.
    await expire(key)
    now = 45.0
    assert admission.reserve(key, target) == "duplicate_expired"

    # Suppression neither changes the request identity nor charges the only per-user request slot.
    request = {"room": ("request", "!other", "$root"), "thread": ("request", "!room", "$other")}.get(change, key[2])
    alternate = (key[0], key[1], request)
    pin = replace(target, ed25519="rotated") if change == "signing_key" else target
    assert admission.reserve(alternate, pin) is None
    now = 46.0
    assert admission.reserve(key, target) == ("duplicate_in_flight" if alternate == key else "rate_limited_global")
    now = 57.0
    await expire(alternate)
    assert len(admission._expired) == 1  # Kept one wave even though no admission needed to prune during the timeout.
    assert admission.reserve(key, target) is None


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
        body = await request.json() if request.can_read_body else {}
        if request.path.endswith("/joined_members"):
            assert (request.headers["Authorization"], request.query_string) == ("Bearer test-token", "")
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
            consumer_id=uuid4(),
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
        with patch.object(client, "encrypted_to_device", wraps=client.encrypted_to_device) as encrypted_send:
            await _sender(client, pin_for(peer))(content={"secret": "value"})
        assert encrypted_send.await_args.kwargs == {"recipient_ed25519": pin_for(peer).ed25519}
        assert [item["path"].rsplit("/", 2)[-2:] for item in requests[:2]] == [["keys", "query"], ["keys", "claim"]]
        (put,) = wire_puts(requests)
        assert set(put["body"]["messages"]) == {RECIPIENT}
        assert set(put["body"]["messages"][RECIPIENT]) == {"DESKTOP"}
        assert "secret" not in str(put["body"])
        decrypted = await decrypt_peer_put(client, peer, put)
        assert decrypted.source["content"] == {"secret": "value"}
        assert decrypted.authenticated_sender.device_id == "CLOUD"
        assert not client.olm.device_store[RECIPIENT]["DESKTOP"].verified


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{"authorize": lambda: True}, {"delivery_key": "journal-id"}])
async def test_volatile_transport_rejects_scoped_delivery(scope: dict) -> None:
    client = AsyncMock(spec=nio.AsyncClient)
    send = _sender(client, PinnedMatrixDevice(RECIPIENT, "DESKTOP", "ed25519"))
    with pytest.raises(OlmToDeviceError, match="cannot be combined with authorize or delivery_key"):
        await send(content={}, volatile=True, **scope)
    client.encrypted_to_device.assert_not_awaited()


@pytest.mark.asyncio
async def test_volatile_custom_header_send_stops_on_connection_close(tmp_path: Path) -> None:
    async with olm_transport(durable_path=tmp_path / "crypto") as (client, peer, requests, _):
        client.config = replace(client.config, custom_headers={"X-Test": "guard"})
        send = _sender(client, pin_for(peer))
        await send(content={})  # Establish the pinned device and session.
        requests.clear()

        async def disconnect(req: ClientRequest, _conn: Connection) -> ClientResponse:
            assert req.headers["X-Test"] == "guard"
            await client.close()
            raise ServerDisconnectedError

        with patch.object(ClientRequest, "send", disconnect), pytest.raises(OlmToDeviceError, match="closed"):
            await send(content={}, volatile=True)
        assert not requests
        assert client.client_session is None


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
    refuse = _refuse_first_put(400)
    other_keys: dict = {}
    other_user = "@other:example.org"

    def on_request(path: str) -> web.Response | None:
        for key, endpoint in (("device_keys", "query"), ("one_time_keys", "claim")):
            if other_keys and path.endswith(f"/keys/{endpoint}"):
                return web.json_response({key: {other_user: {"OTHER": other_keys[key]}}})
        return refuse(path)

    async with olm_transport(on_request=on_request) as (client, peer, requests, _):
        with pytest.raises(OlmToDeviceError, match="delivery failed"):
            await _sender(client, pin_for(peer))(content={}, authorize=lambda: True)
        other = nio.AsyncClient(client.homeserver, other_user, "OTHER", config=client.config)
        other.restore_login(other_user, "OTHER", "test-token")
        try:
            other_keys.update(other.olm.share_keys())
            send_other = _sender(client, pin_for(other))
            with pytest.raises(OlmToDeviceSendAbortedError):
                await send_other(content={}, authorize=lambda: True)
            assert len(wire_puts(requests)) == 1
            await send_other(content={}, authorize=lambda: True)
            first, second = wire_puts(requests)
            assert first["path"] != second["path"]
            assert set(second["body"]["messages"][other_user]) == {"OTHER"}
        finally:
            other.store.database.close()


async def _abandon_put(client: MindRoomAsyncClient, target: PinnedMatrixDevice, *, scoped: bool = True) -> str:
    with _cancel_before_put(client), pytest.raises(asyncio.CancelledError):
        await _sender(client, target)(content={}, authorize=(lambda: True) if scoped else None)
    return client._durable_session._crypto._pending()[0].request_id


@pytest.mark.asyncio
@pytest.mark.parametrize("drain", ["pin-verification", "maintenance", "fresh-send"])
async def test_live_durable_drain_retires_abandoned_scoped_put(tmp_path: Path, drain: str) -> None:
    async with olm_transport(durable_path=tmp_path / "crypto") as (client, peer, requests, _):
        target = pin_for(peer)
        abandoned = await _abandon_put(client, target)
        source = client._durable_session
        if drain == "pin-verification":
            assert (await resolve_pinned_device(client, target)).ed25519 == target.ed25519
        elif drain == "maintenance":
            await source._outbound.maintain()
        assert not wire_puts(requests)
        await _sender(client, target)(content={"fresh": 1})
        (put,) = wire_puts(requests)
        assert not put["path"].endswith(abandoned)
        assert source._crypto._pending() is None


@pytest.mark.asyncio
async def test_retirement_rechecks_pending_request_at_transaction_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with olm_transport(durable_path=tmp_path) as (client, _, requests, _):
        source = client._durable_session
        assert source is not None
        outbound = source._outbound
        transaction = outbound.async_transaction
        async with transaction():
            old = outbound.crypto.enqueue_to_device("m.room.encrypted", {}, request_id="old")

        @asynccontextmanager
        async def replace_before_entry() -> AsyncIterator[None]:
            # Settle another operation before the retirement transaction can enter.
            async with transaction():
                outbound.crypto.discard_unsent_to_device(old)
                outbound.crypto.enqueue_to_device("m.room.encrypted", {}, request_id="replacement")
            async with transaction():
                yield

        monkeypatch.setattr(outbound, "async_transaction", replace_before_entry)
        await client.retire_pending_encrypted_to_device(old.request_id)

        pending = outbound.crypto._pending()
        assert pending is not None
        assert pending[0].request_id == "replacement"
        assert not source.poisoned
        assert not requests


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [False, True], ids=["legacy", "tagged"])
async def test_open_desktop_client_retires_ciphertext_only_after_validating_stream(
    tmp_path: Path,
    scoped: bool,
) -> None:
    async with olm_transport() as (client, peer, requests, _):
        target = pin_for(peer)
        saved = DesktopMatrixSession(client.homeserver, SENDER, "CLOUD", "test-token")
        paths = runtime_paths(tmp_path)
        owner = await _open_owned_session(saved, runtime_paths=paths, allow_create=True)
        try:
            old_tx = await _abandon_put(owner.client, target, scoped=scoped)
        finally:
            await owner.close()
        assert old_tx.startswith("mindroom-scoped-") is scoped
        binding_path = _desktop_transport_binding_path(paths, saved)
        binding = binding_path.read_text()
        binding_path.write_text(json.dumps(json.loads(binding) | {"stream_id": str(uuid4())}))
        with (
            patch.object(MindRoomAsyncClient, "retire_pending_encrypted_to_device") as retire,
            pytest.raises(DesktopSessionError, match="different durable stream"),
        ):
            await open_desktop_client(saved, paths)
        retire.assert_not_called()
        binding_path.write_text(binding)
        reopened = await open_desktop_client(saved, paths)
        try:
            assert reopened.source._crypto._pending() is None
            assert (await resolve_pinned_device(reopened.client, target)).ed25519 == target.ed25519
            assert not wire_puts(requests)
            await _sender(reopened.client, target)(content={"fresh": 1})
            (put,) = wire_puts(requests)
            assert not put["path"].endswith(old_tx)
        finally:
            await reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("durable", [False, True], ids=["ordinary", "durable"])
@pytest.mark.parametrize("strip", [False, True], ids=["unchanged", "rescoped"])
async def test_scoped_retry_uses_one_put_for_current_content(tmp_path: Path, durable: bool, strip: bool) -> None:
    """An unchanged retry is idempotent; a rescoped retry cannot replay the old ciphertext."""
    path = tmp_path / "crypto" if durable else None
    # Durable nio internally retries 5xx, so use 400 to return to the application there.
    refuse = _refuse_first_put(400 if durable else 503)
    async with olm_transport(durable_path=path, on_request=refuse) as (client, peer, requests, _):
        send = partial(_sender(client, pin_for(peer)), delivery_key="journal-id", authorize=lambda: True)
        with pytest.raises(OlmToDeviceError, match="delivery failed"):
            await send(content={"text": "receipt", "screenshot": "test screenshot"})
        content = {"text": "receipt"} if strip else {"screenshot": "test screenshot", "text": "receipt"}
        if strip and not durable:
            with pytest.raises(OlmToDeviceSendAbortedError):
                await send(content=content)
        await send(content=content)
        first, retry = wire_puts(requests)
        assert (first["path"] != retry["path"]) is strip
        assert (first["body"] != retry["body"]) is strip


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", [False, True], ids=["aiohttp-retry", "same-origin-redirect"])
async def test_scoped_http_handoff_rechecks_authority(monkeypatch: pytest.MonkeyPatch, redirect: bool) -> None:
    allowed = True
    send = ClientRequest.send

    async def dispatch(req: ClientRequest, conn: Connection) -> ClientResponse:
        nonlocal allowed
        if req.method == "PUT" and allowed:
            allowed = False
            if not redirect:
                raise ServerDisconnectedError
        return await send(req, conn)

    def on_request(path: str) -> web.Response | None:
        if redirect and "/sendToDevice/" in path:
            return web.Response(status=307, headers={"Location": f"{path}-redirected"})
        return None

    monkeypatch.setattr(ClientRequest, "send", dispatch)
    async with olm_transport(on_request=on_request) as (client, peer, requests, _):
        with pytest.raises(OlmToDeviceSendAbortedError):
            await _sender(client, pin_for(peer))(content={}, authorize=lambda: allowed)
        assert len(wire_puts(requests)) == int(redirect)


@pytest.mark.asyncio
async def test_resolve_pinned_device_rejects_missing_fresh_identity() -> None:
    async with olm_transport() as (client, peer, _, query_override):
        target = pin_for(peer)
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
