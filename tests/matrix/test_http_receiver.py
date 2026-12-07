"""Exercise Matrix HTTP discovery, ingress eligibility and write freshness."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.bot import AgentBot
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.matrix import http_receiver
from mindroom.matrix.http_protocol import HTTP_HELLO_REQUEST_TYPE, HTTP_HELLO_RESPONSE_TYPE
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestrator import _MultiAgentOrchestrator
from mindroom.runtime_shutdown import ENTITY_REMOVED_SHUTDOWN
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
from tests.matrix.http_wire_fixtures import GET_REQUEST, HELLO_AGENT, HELLO_RESPONSE, HELLO_ROOM, POST_REQUEST

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

pytestmark = pytest.mark.asyncio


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
) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    other = make_bot(target, paths, bot_id="@mindroom_other:example.org")
    steward = make_bot(target, paths)
    other.steward = False

    # The same sender and request ID reach the non-steward before the steward.
    assert other.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
    pending = steward.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert pending is not None
    await pending
    other.client.joined_members.assert_not_awaited()
    other.client.encrypted_to_device.assert_not_awaited()
    assert steward.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE


@pytest.mark.parametrize("transition", ["quiesce", "restart_backoff", "retire"])
async def test_room_hello_fails_over_to_the_live_peer(paths: RuntimePaths, transition: str) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    config = validate_config_with_runtime(
        {
            "agents": {name: {"display_name": name} for name in ("high", "low")},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
        },
        paths,
    )
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    runtime.matrix_http_target = target
    bots = []
    wire = []
    for name, power in [("high", 100), ("low", 0)]:
        user_id = f"@mindroom_{name}:example.org"
        peer = make_bot(target, paths, bot_id=user_id)
        peer.client.rooms[ROOM_ID].power_levels.users[user_id] = power
        bot = AgentBot(AgentMatrixUser(name, user_id, name, None), rooms=[ROOM_ID], orchestrator=runtime)
        runtime.fleet.add(name, bot)
        bot.client = peer.client
        bot.running = True
        bot.mark_sync_loop_started()
        assert runtime.agent_reply_membership_sync.observer_frame_settled(user_id)
        bot._register_matrix_http_receiver(peer.client)
        peer.callback = peer.client.on_matrix_http_event
        bots.append(bot)
        wire.append(peer)

    high, low = bots
    assert runtime.http_room_steward(ROOM_ID) is high
    if transition == "quiesce":
        await high.quiesce_matrix_ingestion()
    elif transition == "restart_backoff":
        high.invalidate_agent_reply_memberships(reason="receive_loop_ended")
    else:
        await high.prepare_for_sync_shutdown(shutdown_intent=ENTITY_REMOVED_SHUTDOWN)

    assert high.running  # Still registered, with the same cached power and device.
    assert runtime.http_room_steward(ROOM_ID) is low
    assert wire[0].schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
    assert wire[0].schedule(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE) is None
    assert wire[0].schedule(GET_REQUEST) is None
    await wire[1].receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert wire[1].reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    if transition == "restart_backoff":
        high.mark_sync_loop_started()
        assert runtime.http_room_steward(ROOM_ID) is low
        assert runtime.agent_reply_membership_sync.observer_frame_settled(high.matrix_id.full_id)
        assert runtime.http_room_steward(ROOM_ID) is high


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
    assert bot.callback(plain) is None  # Even if forced past the client's class filter.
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
    expires_ms: int,
    delay: int,
    code: str,
) -> None:
    download = AsyncMock()
    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    pending = bot.schedule(mxc_request(expires_at_ms=expires_ms))
    assert pending is not None
    monkeypatch.setattr(http_receiver, "now_ms", lambda: NOW + delay)
    await pending
    assert bot.reply()["error"]["code"] == code
    download.assert_not_awaited()
