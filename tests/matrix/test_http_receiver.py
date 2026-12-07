"""Exercise Matrix HTTP discovery, ingress eligibility and write freshness."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.matrix import http_receiver
from mindroom.matrix.http_protocol import HTTP_HELLO_REQUEST_TYPE, HTTP_HELLO_RESPONSE_TYPE
from mindroom.matrix.http_receiver import MatrixHttpTarget
from tests.access_schema_support import joined_members_response
from tests.matrix.http_receiver_support import (
    BOT_ID,
    EPOCH,
    NOW,
    ROOM_ID,
    USER_ID,
    make_bot,
    mxc_request,
    unexpected_asgi,
)
from tests.matrix.http_wire_fixtures import HELLO_AGENT, HELLO_RESPONSE, HELLO_ROOM, POST_REQUEST

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from mindroom.constants import RuntimePaths
    from mindroom.matrix.olm_to_device import ToDeviceCallbackWrapper

pytestmark = pytest.mark.asyncio


@pytest.fixture
def queued_callbacks() -> tuple[ToDeviceCallbackWrapper, list[Callable[[], Awaitable[None]]]]:
    pending: list[Callable[[], Awaitable[None]]] = []

    def hold(callback: Callable[[nio.AuthenticatedToDeviceEvent], Awaitable[None]]) -> Callable[..., Awaitable[None]]:
        async def schedule(event: nio.AuthenticatedToDeviceEvent) -> None:
            pending.append(partial(callback, event))

        return schedule

    return hold, pending


async def test_p2_p3_only_room_steward_or_addressed_joined_agent_answers_hello(paths: RuntimePaths) -> None:
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert bot.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    bot.client.encrypted_to_device.reset_mock()
    bot.steward = False
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    bot.client.encrypted_to_device.assert_not_awaited()
    await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
    assert bot.reply(HTTP_HELLO_RESPONSE_TYPE) == {**HELLO_RESPONSE, "request_id": "hello-agent-1"}
    bot.client.encrypted_to_device.reset_mock()
    for members in [(USER_ID,), (BOT_ID,)]:
        bot.client.joined_members.return_value = joined_members_response(ROOM_ID, *members)
        await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
    bot.client.encrypted_to_device.assert_not_awaited()


async def test_room_hello_fanout_does_not_let_non_steward_reserve_the_shared_id(
    paths: RuntimePaths,
    queued_callbacks: tuple[ToDeviceCallbackWrapper, list[Callable[[], Awaitable[None]]]],
) -> None:
    hold, pending = queued_callbacks
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    other = make_bot(target, paths, bot_id="@mindroom_other:example.org", wrap=hold)
    steward = make_bot(target, paths, wrap=hold)
    other.steward = False

    # The same sender and request ID reach the non-steward before the steward.
    await other.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    await steward.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert len(pending) == 1
    await pending.pop()()
    other.client.joined_members.assert_not_awaited()
    other.client.encrypted_to_device.assert_not_awaited()
    assert steward.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE


async def test_room_hello_rechecks_steward_after_joined_members_lookup(paths: RuntimePaths) -> None:
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        bot.steward = False
        return joined_members_response(ROOM_ID, USER_ID, BOT_ID)

    bot.client.joined_members.side_effect = joined_members
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    bot.client.joined_members.assert_awaited_once_with(ROOM_ID)
    bot.client.encrypted_to_device.assert_not_awaited()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"expires_at_ms": NOW + 85_001}, "invalid_request"),
        ({"expires_at_ms": NOW - 5001}, "request_expired"),
        ({"epoch": "ep_00000000000000000000000000000000"}, "epoch_mismatch"),
    ],
)
async def test_n7_n8_freshness_precedes_download(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    change: dict,
    error: str,
) -> None:
    download = AsyncMock()
    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    await bot.receive(mxc_request(**change))
    assert bot.reply()["error"]["code"] == error
    download.assert_not_awaited()


@pytest.mark.parametrize("device_changed", [False, True], ids=["N7-after-mxc", "changed-olm-pin"])
async def test_no_dispatch_if_freshness_or_olm_authority_changes_during_download(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    device_changed: bool,
) -> None:
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)

    async def download(*_args: object, **_kwargs: object) -> bytes:
        await asyncio.sleep(0)
        if device_changed:
            bot.client.olm.device_store[USER_ID]["DEVICE"].deleted = True
        else:
            monkeypatch.setattr(http_receiver, "now_ms", lambda: POST_REQUEST["expires_at_ms"] + 5001)
        return bytes(48)

    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    await bot.receive(mxc_request())
    if device_changed:
        bot.client.encrypted_to_device.assert_not_awaited()
    else:
        assert bot.reply()["error"]["code"] == "request_expired"


@pytest.mark.parametrize("user", ["@alice:other.org", "@*:example.org", "not-concrete"])
async def test_n13_ineligible_even_if_the_event_has_an_olm_device(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    user: str,
) -> None:
    download = AsyncMock()
    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths, user=user)
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    await bot.receive(mxc_request())
    bot.client.joined_members.assert_not_awaited()
    bot.client.encrypted_to_device.assert_not_awaited()
    download.assert_not_awaited()


async def test_n14_backend_does_not_treat_plaintext_or_roster_claims_as_a_device_pin(paths: RuntimePaths) -> None:
    # The owner-signature and agent-prefix portions of N14 are frontend checks. The backend
    # never consults a room creator's roster for to-device authentication.
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    source = {"sender": USER_ID, "type": HTTP_HELLO_REQUEST_TYPE, "content": HELLO_ROOM}
    plain = nio.ToDeviceEvent.parse_event(source)
    assert isinstance(plain, nio.UnknownToDeviceEvent)
    await bot.callback(plain)  # type: ignore[arg-type]  # Force delivery even though NIO filters the event class.
    await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE, sender="@mindroom_code:other.org")
    custom = "@custom:example.org"
    bot.client.joined_members.return_value = joined_members_response(ROOM_ID, BOT_ID, custom)
    bot.client.olm.device_store[custom] = {}
    await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE, sender=custom)
    bot.client.joined_members.assert_not_awaited()
    bot.client.encrypted_to_device.assert_not_awaited()


@pytest.mark.parametrize(
    ("expires_ms", "delay", "code"),
    [(NOW, 5001, "request_expired"), (NOW + 85_001, 100, "invalid_request")],
)
async def test_n7_expiry_is_checked_at_admission_and_after_queueing(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    queued_callbacks: tuple[ToDeviceCallbackWrapper, list[Callable[[], Awaitable[None]]]],
    expires_ms: int,
    delay: int,
    code: str,
) -> None:
    hold, pending = queued_callbacks
    download = AsyncMock()
    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths, wrap=hold)
    await bot.receive(mxc_request(expires_at_ms=expires_ms))
    monkeypatch.setattr(http_receiver, "now_ms", lambda: NOW + delay)
    await pending.pop()()
    assert bot.reply()["error"]["code"] == code
    download.assert_not_awaited()
