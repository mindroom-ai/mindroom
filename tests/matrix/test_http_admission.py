"""Test deployment-wide Matrix HTTP limits and draining active requests."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
from functools import partial
from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.matrix import http_receiver, olm_to_device
from mindroom.matrix.http_protocol import HTTP_CANCEL_TYPE, MAX_MXC_BODY_BYTES
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.matrix.media import decrypt_media_bytes
from tests.matrix.http_receiver_support import EPOCH, USER_ID, make_bot, mxc_request, unexpected_asgi
from tests.matrix.http_wire_fixtures import GET_REQUEST, MXC_BODY, POST_REQUEST

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import BinaryIO

    from starlette.types import Receive, Scope, Send

    from mindroom.constants import RuntimePaths

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("bytes_budget", [False, True], ids=["per-user-concurrency", "32-MiB-budget"])
async def test_two_bots_share_admission_and_drain_cancels_stragglers(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    bytes_budget: bool,
) -> None:
    arrived: asyncio.Queue[None] = asyncio.Queue()
    cancelled = 0

    async def stall(*_args: object, **_kwargs: object) -> bytes:
        nonlocal cancelled
        arrived.put_nowait(None)
        try:
            await asyncio.Future()
        finally:
            cancelled += 1
        raise AssertionError

    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", stall)

    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        await stall(scope, receive, send)

    target = MatrixHttpTarget(app, EPOCH)
    bots = [make_bot(target, paths), make_bot(target, paths, bot_id="@mindroom_other:example.org")]
    raw = mxc_request(body_mxc={**MXC_BODY, "size": MAX_MXC_BODY_BYTES}) if bytes_budget else GET_REQUEST
    admitted = 2 if bytes_budget else 12
    tasks = [asyncio.create_task(bots[i % 2].receive({**raw, "request_id": f"held-{i}"})) for i in range(admitted)]
    async with asyncio.timeout(3):
        for _ in tasks:
            await arrived.get()
    await bots[0].receive({**raw, "request_id": "held-0"})  # duplicate in flight
    refused_ids = [f"refused-{i}" for i in range(3)]
    for request_id in refused_ids:
        await bots[0].receive({**raw, "request_id": request_id})
    await bots[1].receive({**raw, "request_id": "next"})
    await asyncio.sleep(0)
    replies = [call.args[0].content for call in bots[0].client.encrypted_to_device.await_args_list]
    assert [reply["request_id"] for reply in replies] == refused_ids
    for reply in replies:
        assert reply["error"]["code"] == "overloaded"
        assert reply["error"]["retry_after_ms"] == 2000
    assert bots[1].reply() == {**bots[0].reply(), "request_id": "next"}
    await target.drain(timeout_seconds=0)
    assert cancelled == admitted
    assert all(task.cancelled() for task in tasks)
    assert not target.request_admission.active
    assert target._try_reserve_bytes(32 * 1024 * 1024)
    target._release_bytes(32 * 1024 * 1024)
    bots[1].client.encrypted_to_device.reset_mock()
    await bots[1].receive(GET_REQUEST)
    bots[1].client.encrypted_to_device.assert_not_awaited()


@pytest.mark.parametrize("window", [80.0, 400.0])
async def test_window_refusal_waits_for_oldest_live_stamp(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    window: float,
) -> None:
    monkeypatch.setattr(olm_to_device, "time", SimpleNamespace(monotonic=lambda: 500.0))
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    target.request_admission.window_seconds = window
    target.request_admission.max_user_requests = 2
    target.request_admission.rates[USER_ID] = [499.0 - window, 424.25, 499.0]
    bot = make_bot(target, paths)
    waits = []
    for request_id in ("first", "second"):
        assert bot.schedule({**GET_REQUEST, "request_id": request_id}) is None
        await asyncio.sleep(0)
        error = bot.reply()["error"]
        assert error["code"] == "rate_limited"
        wait = error["retry_after_ms"]
        assert type(wait) is int
        waits.append(wait)
    if window == 80:
        assert all(4250 <= wait < 4500 for wait in waits)
        assert waits[0] != waits[1]
    else:
        assert waits == [300_000, 300_000]
    await target.drain()


async def test_cancelling_the_drain_joins_handlers_before_propagating(paths: RuntimePaths) -> None:
    entered = asyncio.Event()
    finished = asyncio.Event()

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0)
            finished.set()

    target = MatrixHttpTarget(app, EPOCH)
    bot = make_bot(target, paths)
    handler = asyncio.create_task(bot.receive(GET_REQUEST))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        drain = asyncio.create_task(target.drain())
        await asyncio.sleep(0)
        assert target.closing
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain
        assert handler.cancelled()
        assert finished.is_set()
        assert not target.request_admission.active
    finally:
        handler.cancel()
        await asyncio.gather(handler, return_exceptions=True)


@pytest.mark.parametrize("via_event", [False, True], ids=["task", "event"])
async def test_cancelling_before_entry_releases_the_slot(paths: RuntimePaths, via_event: bool) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    bot = make_bot(target, paths)
    pending = bot.schedule(GET_REQUEST)
    assert pending is not None
    assert target.request_admission.active
    if via_event:
        assert bot.schedule({"v": 1, "request_id": GET_REQUEST["request_id"]}, HTTP_CANCEL_TYPE) is None
    else:
        pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert not target.request_admission.active
    bot.client.encrypted_to_device.assert_not_awaited()
    assert target._outcomes["request", "drop", "cancelled", ""].total() == 1


async def test_shared_budget_covers_real_encrypted_uploads_in_flight(paths: RuntimePaths) -> None:
    # A 5 MiB binary workspace file is over 6 MiB on the HTTP wire once base64 encoded.
    payload = b'{"content":"' + base64.b64encode(bytes(5 * 1024 * 1024)) + b'"}'

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": payload})

    started: asyncio.Queue[tuple[str, bytes]] = asyncio.Queue()
    uploads = count()
    release = asyncio.Event()

    async def upload(
        *,
        data_provider: Callable[[object, object], BinaryIO],
        filesize: int,
        **_kwargs: object,
    ) -> tuple[nio.UploadResponse, None]:
        with data_provider(None, None) as body:
            ciphertext = body.read()
        assert len(ciphertext) == filesize == len(payload)
        assert ciphertext != payload
        uri = f"mxc://example.org/upload{next(uploads)}"
        started.put_nowait((uri, ciphertext))
        await release.wait()
        return nio.UploadResponse(uri), None

    target = MatrixHttpTarget(app, EPOCH)
    bots = [
        make_bot(target, paths),
        make_bot(target, paths, user="@bob:example.org", bot_id="@mindroom_other:example.org"),
    ]
    replied: asyncio.Queue[None] = asyncio.Queue()
    for bot in bots:
        bot.client.upload.side_effect = upload
        bot.client.encrypted_to_device.side_effect = lambda *_args, **_kwargs: replied.put_nowait(None)
    tasks = [asyncio.create_task(bot.receive({**GET_REQUEST, "request_id": f"held-{i}"})) for i, bot in enumerate(bots)]
    try:
        async with asyncio.timeout(3):
            ciphertexts = dict([await started.get() for _ in bots])
            for i, bot in enumerate(bots):
                await bot.receive({**GET_REQUEST, "request_id": f"refused-{i}"})
                await replied.get()
                response = bot.reply()
                assert response["request_id"] == f"refused-{i}"
                assert response["error"]["code"] == "overloaded"
                assert response["error"]["retryable"] is True
                assert "retry_after_ms" not in response["error"]  # The reads already produced response bytes.
        assert started.empty()
    finally:
        release.set()
        await asyncio.gather(*tasks)
    for bot in bots:
        media = bot.reply()["body_mxc"]
        assert (
            decrypt_media_bytes(
                ciphertexts[media["url"]],
                key=media["key"]["k"],
                sha256=media["hashes"]["sha256"],
                iv=media["iv"],
            )
            == payload
        )
    assert target._bytes == 0


async def test_quota_exhaustion_after_bodyless_mutation_marks_outcome_unknown(paths: RuntimePaths) -> None:
    mutations: list[str] = []

    async def app(scope: Scope, _receive: Receive, send: Send) -> None:
        mutations.append(scope["method"])
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b'{"joined":true}'})

    target = MatrixHttpTarget(app, EPOCH)
    bot = make_bot(target, paths)
    assert target._try_reserve_bytes(32 * 1024 * 1024)
    try:
        request = {**POST_REQUEST, "path": "/api/call-transcripts/v1/rooms/!room1:example.org/call"}
        del request["body_b64"]
        await bot.receive(request)
        assert mutations == ["POST"]
        error = bot.reply()["error"]
        assert error["code"] == "internal_error"
        assert "retry_after_ms" not in error
    finally:
        target._release_bytes(32 * 1024 * 1024)


async def test_notice_concurrency_is_bounded() -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    seen: list[int] = []
    unblock = asyncio.Event()

    async def send(index: int) -> None:
        seen.append(index)
        await unblock.wait()

    for index in range(33):
        target.send_notice(partial(send, index), start_task=asyncio.create_task)
    assert target._outcomes == {("request", "refusal_delivery", "refusal_delivery_failed", ""): {"<0.25s": 1}}
    await asyncio.sleep(0)
    assert seen == list(range(32))
    unblock.set()
    await target.drain()
    target.send_notice(partial(send, 33), start_task=asyncio.create_task)
    assert not target._outcomes
