"""Test deployment-wide Matrix HTTP limits and draining active requests."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING

import pytest

from mindroom.matrix import http_receiver
from mindroom.matrix.http_protocol import MAX_MXC_BODY_BYTES
from mindroom.matrix.http_receiver import MatrixHttpTarget
from tests.matrix.http_receiver_support import EPOCH, make_bot, mxc_request, unexpected_asgi
from tests.matrix.http_wire_fixtures import GET_REQUEST, MXC_BODY

if TYPE_CHECKING:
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
    admitted = 4 if bytes_budget else 6
    tasks = [asyncio.create_task(bots[i % 2].receive({**raw, "request_id": f"held-{i}"})) for i in range(admitted)]
    async with asyncio.timeout(3):
        for _ in tasks:
            await arrived.get()
    await bots[0].receive({**raw, "request_id": "held-0"})  # duplicate in flight
    await bots[0].receive({**raw, "request_id": "refused"})
    await bots[1].receive({**raw, "request_id": "throttled"})
    await asyncio.sleep(0)
    assert bots[0].reply()["request_id"] == "refused"
    assert bots[0].reply()["error"]["code"] == "overloaded"
    assert bots[0].reply()["error"]["retry_after_ms"] > 0
    bots[1].client.encrypted_to_device.assert_not_awaited()
    await target.drain(timeout_seconds=0)
    assert cancelled == admitted
    assert all(task.cancelled() for task in tasks)
    assert not target.request_admission.active
    assert target._try_reserve_bytes(32 * 1024 * 1024)
    target._release_bytes(32 * 1024 * 1024)
    await bots[1].receive(GET_REQUEST)
    bots[1].client.encrypted_to_device.assert_not_awaited()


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


async def test_notice_limit_is_shared_across_devices() -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    seen: list[int] = []
    unblock = asyncio.Event()

    async def send(index: int) -> None:
        seen.append(index)
        await unblock.wait()

    for index in range(9):
        target.send_notice((f"@user{index}:example.org", "DEVICE", "busy"), partial(send, index))
    await asyncio.sleep(0)
    assert seen == list(range(8))
    unblock.set()
    await target.drain()
