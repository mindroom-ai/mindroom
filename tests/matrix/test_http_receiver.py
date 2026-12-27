"""Exercise Matrix HTTP discovery, ingress eligibility and write freshness."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest
from structlog.contextvars import bound_contextvars, merge_contextvars
from structlog.testing import capture_logs

from mindroom.bot import AgentBot
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.matrix import http_receiver, olm_to_device
from mindroom.matrix.http_protocol import HTTP_HELLO_REQUEST_TYPE, HTTP_HELLO_RESPONSE_TYPE
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.matrix.olm_to_device import ToDeviceDroppedError
from mindroom.matrix.users import AgentMatrixUser
from mindroom.orchestration.bot_receivers import register_bot_receivers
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
from tests.matrix.http_wire_fixtures import (
    GET_REQUEST,
    HELLO_AGENT,
    HELLO_RESPONSE,
    HELLO_ROOM,
    NO_CONTENT,
    POST_REQUEST,
)

if TYPE_CHECKING:
    from starlette.types import Receive, Scope, Send
    from structlog.typing import EventDict

    from mindroom.constants import RuntimePaths
    from tests.matrix.http_receiver_support import ReceiverBot

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("fake_plain_member_reads")]


def _summary(level: str, *outcomes: tuple[str, str, str, int]) -> dict[str, object]:
    return {
        "event": "matrix_http_summary",
        "log_level": level,
        "outcomes": [
            {"kind": kind, "stage": stage, "reason": reason, "count": count} for kind, stage, reason, count in outcomes
        ],
    }


def _without_elapsed_buckets(logs: list[EventDict]) -> list[EventDict]:
    for event in logs:
        if event["event"] == "matrix_http_summary":
            for outcome in event["outcomes"]:
                assert sum(outcome.pop("elapsed_buckets").values()) == outcome["count"]
    return logs


async def test_shared_summary_flushes_when_traffic_stops(paths: RuntimePaths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(http_receiver, "_SUMMARY_INTERVAL", 0.01)
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    bot = make_bot(target, paths)
    other = make_bot(target, paths, bot_id="@mindroom_other:example.org")
    emitted = asyncio.Event()

    def signal_summary(_logger: object, _method: str, event: EventDict) -> EventDict:
        if event["event"] == "matrix_http_summary":
            emitted.set()
        return event

    with capture_logs(processors=[merge_contextvars, signal_summary]) as logs:
        with bound_contextvars(room_id=ROOM_ID, user_id=USER_ID):
            held = bot.schedule(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
            assert held is not None
            for _ in range(100):
                assert bot.schedule(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE) is None
                assert other.schedule(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE) is None
        assert logs == []
        await held
        await asyncio.wait_for(emitted.wait(), timeout=2)
        await target.drain()

    assert _without_elapsed_buckets(logs) == [
        _summary(
            "info",
            ("hello", "answered", "ok", 1),
            ("hello", "reserve", "duplicate_in_flight", 200),
        ),
    ]


async def test_drain_batches_dispatch_refusal_and_failed_deliveries(paths: RuntimePaths) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    target.request_admission.max_user_in_flight = 1
    bot = make_bot(target, paths)
    bot.client.encrypted_to_device.side_effect = nio.LocalProtocolError("private transport error")

    with capture_logs(processors=[merge_contextvars]) as logs, bound_contextvars(device_id="DEVICE", user_id=USER_ID):
        held = bot.schedule({**POST_REQUEST, "epoch": "stale"})
        assert held is not None
        assert bot.schedule(GET_REQUEST) is None
        await held
        timer = target._summary_timer
        assert timer is not None
        await target.drain()
        assert timer.cancelled()
        await target.drain()

    assert _without_elapsed_buckets(logs) == [
        {"event": "matrix_http_delivery_failed", "log_level": "debug", "error_type": "OlmToDeviceError"},
        {"event": "matrix_http_refusal_delivery_failed", "log_level": "debug", "error_type": "OlmToDeviceError"},
        _summary(
            "warning",
            ("request", "delivery", "delivery_failed", 1),
            ("request", "dispatch", "epoch_mismatch", 1),
            ("request", "refusal_delivery", "refusal_delivery_failed", 1),
            ("request", "reserve", "rate_limited_user_inflight", 1),
        ),
    ]


async def test_refusal_drops_when_sender_device_changes_before_reply(paths: RuntimePaths) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    target.request_admission.max_user_in_flight = 0
    bot = make_bot(target, paths)

    with capture_logs() as logs:
        assert bot.schedule(GET_REQUEST) is None
        bot.client.olm.device_store[USER_ID]["DEVICE"].deleted = True
        await target.drain()

    bot.client.encrypted_to_device.assert_not_awaited()
    assert _without_elapsed_buckets(logs) == [
        _summary(
            "info",
            ("request", "drop", "sender_device_changed", 1),
            ("request", "reserve", "rate_limited_user_inflight", 1),
        ),
    ]


@pytest.mark.parametrize(("error_type", "code"), [(TimeoutError, "timeout"), (RuntimeError, "internal_error")])
async def test_dispatch_failure_buckets_use_elapsed_time_without_exception_details_in_summary(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
    code: str,
) -> None:
    delays = (0, 0.25, 1, 5, 15)
    delay = iter(delays)
    monotonic = 100.0
    clock = SimpleNamespace(monotonic=lambda: monotonic)
    monkeypatch.setattr(http_receiver, "time", clock)
    monkeypatch.setattr(olm_to_device, "time", clock)

    async def app(_scope: Scope, _receive: Receive, _send: Send) -> None:
        nonlocal monotonic
        monotonic += next(delay)
        msg = "private client API details"
        raise error_type(msg)

    target = MatrixHttpTarget(app, EPOCH)
    bot = make_bot(target, paths)
    with capture_logs(processors=[merge_contextvars]) as logs, bound_contextvars(path="/private/path", user_id=USER_ID):
        for _ in delays:
            await bot.receive(GET_REQUEST)
            assert bot.reply()["error"]["code"] == code
        await target.drain()

    debug_logs = (
        [{"event": "matrix_http_dispatch_failed", "log_level": "debug", "error_type": "RuntimeError"}] * len(delays)
        if code == "internal_error"
        else []
    )
    buckets = dict.fromkeys(("<0.25s", "0.25-1s", "1-5s", "5-15s", ">=15s"), 1)
    assert logs[-1]["outcomes"][0]["elapsed_buckets"] == buckets
    assert _without_elapsed_buckets(logs) == [
        *debug_logs,
        _summary("warning", ("request", "dispatch", code, len(delays))),
    ]


async def test_room_eligibility_does_not_restrict_addressed_agent_hello(
    paths: RuntimePaths,
    fake_plain_member_reads: AsyncMock,
) -> None:
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert bot.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    fake_plain_member_reads.assert_awaited_once_with(bot.client, ROOM_ID)
    bot.client.encrypted_to_device.reset_mock()
    bot.eligible = False
    assert bot.schedule({**HELLO_ROOM, "request_id": "another"}, HTTP_HELLO_REQUEST_TYPE) is None
    await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
    assert bot.reply(HTTP_HELLO_RESPONSE_TYPE) == {**HELLO_RESPONSE, "request_id": "hello-agent-1"}
    bot.client.encrypted_to_device.reset_mock()
    for members in [(USER_ID,), (BOT_ID,)]:
        bot.client.joined_members.return_value = joined_members_response(ROOM_ID, *members)
        await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
    bot.client.encrypted_to_device.assert_not_awaited()


async def test_room_hello_fanout_costs_one_slot_per_admission_across_syncs(paths: RuntimePaths) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    _, (_, steward), (_, fallback) = await _room_http_peers(target, paths)
    bots = [make_bot(target, paths, bot_id=f"@mindroom_bot{i}:example.org") for i in range(20)]
    with capture_logs() as logs:
        pending = fallback.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
        assert pending is not None
        for bot in bots[:10]:
            assert bot.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
        await steward.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
        await pending
        for bot in bots[10:]:
            assert bot.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
        await target.drain()
    assert steward.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    assert fallback.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    assert len(target.hello_admission.rates[USER_ID]) == 1
    assert len(target.fallback_hello_admission.rates[USER_ID]) == 1
    assert _without_elapsed_buckets(logs) == [_summary("info", ("hello", "answered", "ok", 2))]


@pytest.mark.parametrize("failure", ["membership", "send"])
async def test_failed_fallback_releases_hello(paths: RuntimePaths, failure: str) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    stale = make_bot(target, paths, bot_id="@mindroom_stale:example.org")
    if failure == "membership":
        stale.client.joined_members.return_value = joined_members_response(ROOM_ID, USER_ID)
    else:
        stale.client.encrypted_to_device.side_effect = nio.LocalProtocolError("send failed")
    pending = stale.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert pending is not None
    await pending
    bot = make_bot(target, paths)
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert bot.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE


async def _room_http_peers(
    target: MatrixHttpTarget,
    paths: RuntimePaths,
) -> tuple[_MultiAgentOrchestrator, tuple[AgentBot, ReceiverBot], tuple[AgentBot, ReceiverBot]]:
    config = validate_config_with_runtime(
        {
            "agents": {"low": {"display_name": "Low"}},
            "models": {"default": {"provider": "openai", "id": "test-model"}},
        },
        paths,
    )
    runtime = _MultiAgentOrchestrator(runtime_paths=paths, config=config)
    runtime.matrix_http_target = target

    async def add_peer(name: str, power: int) -> tuple[AgentBot, ReceiverBot]:
        user_id = f"@mindroom_{name}:example.org"
        peer = make_bot(target, paths, bot_id=user_id)
        peer.client.rooms[ROOM_ID].power_levels.users[user_id] = power
        bot = AgentBot(AgentMatrixUser(name, user_id, name, None), rooms=[ROOM_ID], orchestrator=runtime)
        runtime.fleet.add(name, bot)
        bot.client = peer.client
        bot.running = True
        bot.mark_sync_loop_started()
        assert runtime.agent_reply_membership_sync.observer_frame_settled(user_id)
        await register_bot_receivers(bot, peer.client, callback_wrapper=lambda callback: callback)
        peer.callback = peer.client.on_matrix_http_event
        return bot, peer

    return runtime, await add_peer("router", 100), await add_peer("low", 50)


@pytest.mark.parametrize("stalled_steward", [False, True])
async def test_stalled_room_hello_does_not_block_other_peer(paths: RuntimePaths, stalled_steward: bool) -> None:
    _, (_, steward), (_, fallback) = await _room_http_peers(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    stalled, ready = (steward, fallback) if stalled_steward else (fallback, steward)
    sending, resume = asyncio.Event(), asyncio.Event()

    async def stall(*_args: object, **_kwargs: object) -> None:
        sending.set()
        await resume.wait()

    stalled.client.encrypted_to_device.side_effect = stall
    pending = stalled.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert pending is not None
    try:
        await asyncio.wait_for(sending.wait(), timeout=2)
        reply = ready.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
        assert reply is not None
        await asyncio.wait_for(reply, timeout=2)
        assert ready.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    finally:
        resume.set()
        await pending


async def test_steward_answers_same_id_room_hello_retry_after_success(paths: RuntimePaths) -> None:
    _, (_, steward), _ = await _room_http_peers(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    for replies in (1, 2):
        await steward.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
        assert steward.client.encrypted_to_device.await_count == replies
        assert steward.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE


async def test_fallback_becoming_steward_keeps_original_claim(paths: RuntimePaths) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    runtime, (_, high), (low_bot, low) = await _room_http_peers(target, paths)

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        high.client.rooms[ROOM_ID].power_levels.users[high.client.user_id] = 0
        return joined_members_response(ROOM_ID, USER_ID, low.client.user_id)

    low.client.joined_members.side_effect = joined_members
    await low.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert low.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    assert runtime.http_room_steward(ROOM_ID) is low_bot
    assert high.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
    retry = low.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert retry is not None
    await retry


async def test_room_hello_reaches_only_agent_below_router_power(paths: RuntimePaths) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    runtime, (router, _), (_, agent) = await _room_http_peers(MatrixHttpTarget(app, EPOCH), paths)
    assert runtime.http_room_steward(ROOM_ID) is router
    await agent.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert agent.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    await agent.receive(GET_REQUEST)
    assert agent.reply() == {**NO_CONTENT, "request_id": GET_REQUEST["request_id"]}


@pytest.mark.parametrize("transition", ["quiesce", "restart_backoff", "retire"])
async def test_room_hello_fails_over_to_the_live_peer(paths: RuntimePaths, transition: str) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    runtime, (high, high_wire), (low, low_wire) = await _room_http_peers(target, paths)
    assert runtime.http_room_steward(ROOM_ID) is high
    if transition == "quiesce":
        await high.quiesce_matrix_ingestion()
    elif transition == "restart_backoff":
        high.invalidate_agent_reply_memberships(reason="receive_loop_ended")
    else:
        await high.prepare_for_sync_shutdown(shutdown_intent=ENTITY_REMOVED_SHUTDOWN)

    assert high.running  # Still registered, with the same cached power and device.
    assert runtime.http_room_steward(ROOM_ID) is low
    assert high_wire.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
    if transition != "restart_backoff":
        assert high_wire.schedule(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE) is None
        assert high_wire.schedule(GET_REQUEST) is None
    await low_wire.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert low_wire.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE


async def test_first_frame_after_receive_loop_restart_answers_addressed_http(paths: RuntimePaths) -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert scope["method"] == "POST"
        assert scope["path"] == POST_REQUEST["path"]
        assert (await receive())["body"] == b'{"mode":"fix","target_text":"hello"}'
        await send({"type": "http.response.start", "status": 204, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    runtime, (high, high_wire), (low, low_wire) = await _room_http_peers(MatrixHttpTarget(app, EPOCH), paths)
    assert runtime.http_room_steward(ROOM_ID) is high
    high.invalidate_agent_reply_memberships(reason="receive_loop_ended")
    high.mark_sync_loop_started()
    assert high.running
    assert high.accepting_work
    assert not high.observes_room_members

    # Decrypted to-device events can reach the receiver before the first frame settles.
    mutation = high_wire.schedule(POST_REQUEST)
    assert mutation is not None
    await mutation
    assert high_wire.reply() == {**NO_CONTENT, "request_id": POST_REQUEST["request_id"]}
    hello = high_wire.schedule(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
    assert hello is not None
    await hello
    assert high_wire.reply(HTTP_HELLO_RESPONSE_TYPE) == {**HELLO_RESPONSE, "request_id": HELLO_AGENT["request_id"]}

    assert runtime.http_room_steward(ROOM_ID) is low
    assert high_wire.schedule(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE) is None
    await low_wire.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    assert low_wire.reply(HTTP_HELLO_RESPONSE_TYPE) == HELLO_RESPONSE
    assert runtime.agent_reply_membership_sync.observer_frame_settled(high.matrix_id.full_id)
    assert runtime.http_room_steward(ROOM_ID) is high


async def test_room_hello_rechecks_eligibility_after_joined_members_lookup(paths: RuntimePaths) -> None:
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)

    async def joined_members(_room_id: str) -> nio.JoinedMembersResponse:
        bot.eligible = False
        return joined_members_response(ROOM_ID, USER_ID, BOT_ID)

    bot.client.joined_members.side_effect = joined_members
    await bot.receive(HELLO_ROOM, HTTP_HELLO_REQUEST_TYPE)
    bot.client.joined_members.assert_awaited_once_with(ROOM_ID)
    bot.client.encrypted_to_device.assert_not_awaited()


async def test_admitted_byte_overload_replies_after_a_recent_notice(paths: RuntimePaths) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    target.request_admission.max_user_in_flight = 1
    bot = make_bot(target, paths)

    held = bot.schedule(GET_REQUEST)
    assert held is not None
    assert bot.schedule({**GET_REQUEST, "request_id": "refused"}) is None
    held.cancel()
    with pytest.raises(asyncio.CancelledError):
        await held
    notice = bot.reply()
    assert notice["request_id"] == "refused"
    assert notice["error"]["code"] == "overloaded"

    assert target._try_reserve_bytes(32 * 1024 * 1024)
    admitted = bot.schedule(POST_REQUEST)
    assert admitted is not None
    await admitted

    reply = bot.reply()
    assert reply["request_id"] == POST_REQUEST["request_id"]
    assert reply["error"]["code"] == "overloaded"
    assert reply["error"]["retry_after_ms"] == 2000


@pytest.mark.parametrize(
    ("change", "error"),
    [
        pytest.param({"expires_at_ms": NOW + 85_001}, "invalid_request", id="future-expiry"),
        pytest.param({"expires_at_ms": NOW - 5001}, "request_expired", id="expired"),
        pytest.param({"epoch": "ep_00000000000000000000000000000000"}, "epoch_mismatch", id="wrong-epoch"),
        pytest.param(
            {"path": "/api/rooms/%21room1%3Aexample.org/secret-requests/request"},
            "invalid_request",
            id="secret-answer",
        ),
        pytest.param(
            {"path": "/api/rooms/%21room1%3Aexample.org/%73ecret-requests/request"},
            "invalid_request",
            id="encoded-secret-answer",
        ),
        pytest.param(
            {"path": "/api/rooms/%21room1%3Aexample.org/secret-requests/request///"},
            "invalid_request",
            id="secret-answer-trailing-slashes",
        ),
    ],
)
async def test_refused_mxc_requests_do_not_download(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    change: dict,
    error: str,
) -> None:
    """Enforce request freshness and the inline-only secret answer route before media I/O."""
    download = AsyncMock()
    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    bot = make_bot(MatrixHttpTarget(unexpected_asgi, EPOCH), paths)
    await bot.receive(mxc_request(**change))
    assert bot.reply()["error"]["code"] == error
    download.assert_not_awaited()


@pytest.mark.parametrize(
    "reason",
    ["request_expired", "sender_device_changed", "other"],
    ids=["N7-after-mxc", "changed-olm-pin", "unknown-drop-reason"],
)
async def test_no_dispatch_if_freshness_or_olm_authority_changes_during_download(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
) -> None:
    target = MatrixHttpTarget(unexpected_asgi, EPOCH)
    bot = make_bot(target, paths)

    async def download(*_args: object, **_kwargs: object) -> bytes:
        await asyncio.sleep(0)
        if reason == "other":
            raise ToDeviceDroppedError(reason=ROOM_ID)
        if reason == "sender_device_changed":
            bot.client.olm.device_store[USER_ID]["DEVICE"].deleted = True
        else:
            monkeypatch.setattr(http_receiver, "now_ms", lambda: POST_REQUEST["expires_at_ms"] + 5001)
        return bytes(48)

    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", download)
    with capture_logs() as logs:
        await bot.receive(mxc_request())
        await target.drain()
    stage = "dispatch" if reason == "request_expired" else "drop"
    assert _without_elapsed_buckets(logs) == [_summary("info", ("request", stage, reason, 1))]
    if reason == "request_expired":
        assert bot.reply()["error"]["code"] == "request_expired"
    else:
        bot.client.encrypted_to_device.assert_not_awaited()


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
