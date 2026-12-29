"""Verify Matrix HTTP dispatch and response encoding with ASGI and the real client API."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import httpx
import pytest
from starlette.responses import StreamingResponse
from structlog.contextvars import bound_contextvars, merge_contextvars
from structlog.testing import capture_logs

from mindroom.api.app_state import app_state
from mindroom.api.client_api import create_client_api_app
from mindroom.config.models import ModelConfig
from mindroom.matrix import http_receiver
from mindroom.matrix.authenticated_user import (
    AUTHENTICATED_USER_SCOPE_KEY,
    AuthenticatedMatrixUser,
    MatrixDeviceAddress,
)
from mindroom.matrix.http_protocol import (
    HTTP_HELLO_REQUEST_TYPE,
    HTTP_HELLO_RESPONSE_TYPE,
    MAX_ENVELOPE_JSON_BYTES,
    MAX_INLINE_BODY_BYTES,
    MAX_MXC_BODY_BYTES,
    EncryptedHttpBody,
    encoded_json_size,
)
from mindroom.matrix.http_receiver import MatrixHttpTarget
from mindroom.providers import registry
from tests.api.test_dictation import ALICE, _base_config, _wav
from tests.api.test_plugin_room_agents import ROOM as API_ROOM
from tests.api.test_plugin_room_agents import _paths, _Room
from tests.matrix.http_receiver_support import BOT_ID, EPOCH, NOW, USER_ID, make_bot, mxc_request
from tests.matrix.http_wire_fixtures import (
    GET_REQUEST,
    GET_RESPONSE,
    HELLO_AGENT,
    MXC_BODY,
    NO_CONTENT,
    POST_REQUEST,
    REDIRECT,
)
from tests.minimal_agent_fixtures import ScriptedProvider
from tests.test_model_catalog_receiver import known_devices

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from starlette.types import Message, Receive, Scope, Send

    from mindroom.constants import RuntimePaths

pytestmark = [pytest.mark.asyncio, pytest.mark.usefixtures("enforce_turn_authorization")]


@pytest.mark.usefixtures("paths")
@pytest.mark.parametrize("method", ["GET", "HEAD", "POST"])
async def test_only_the_requesting_device_can_cancel_an_inflight_read(tmp_path: Path, method: str) -> None:
    started, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    room = _Room(_base_config(), _paths(tmp_path), ("assistant",))
    app = create_client_api_app(room.app)

    @app.api_route("/api/cancel-test", methods=[method])
    async def blocked() -> StreamingResponse:
        async def stream() -> AsyncIterator[bytes]:
            yield b"held"
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        return StreamingResponse(stream())

    target = MatrixHttpTarget(app, EPOCH)
    bot = make_bot(target, room.paths, user=ALICE)
    other_user = "@bob:localhost"
    bot.client.olm = known_devices({ALICE: ["DEVICE", "OTHER"], other_user: ["DEVICE"]})
    request = {**GET_REQUEST, "path": "/api/cancel-test", "method": method, "epoch": EPOCH, "expires_at_ms": NOW}
    cancel = {"v": 1, "request_id": request["request_id"]}
    cancel_type = "io.mindroom.http.cancel"
    assert bot.schedule(cancel, cancel_type) is None  # Not yet seen; no reservation or rate charge.
    assert not target.request_admission.rates
    task = bot.schedule(request)
    assert task is not None
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        assert target._bytes == (0 if method == "HEAD" else 8)
        assert bot.schedule(cancel, cancel_type, device_id="OTHER") is None
        assert bot.schedule(cancel, cancel_type, sender=other_user) is None
        assert bot.schedule({**cancel, "v": True}, cancel_type) is None
        assert not task.cancelling()
        assert bot.schedule(cancel, cancel_type) is None
        if method == "POST":
            release.set()
            await task
            assert bot.reply()["status"] == 200
        else:
            await asyncio.wait({task}, timeout=1)
            assert task.cancelled()
            assert cancelled.is_set()
            bot.client.encrypted_to_device.assert_not_awaited()
            assert target._outcomes["request", "drop", "cancelled", ""].total() == 1
        assert not target.request_admission.active
        assert target._bytes == 0
        assert bot.schedule(cancel, cancel_type) is None  # Already finished.
        assert len(target.request_admission.rates[ALICE]) == 1
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await target.drain()


async def test_p4_asgi_scope_contains_only_authenticated_identity_and_http_data(paths: RuntimePaths) -> None:
    async def app(scope: Scope, receive: Receive, send: Send) -> None:
        assert scope["client"] == ("matrix-olm", 0)
        assert scope["server"] == ("matrix-http.internal", 0)
        assert scope["scheme"] == "https"
        assert scope["path"] == "/api/rooms/!room1:example.org/agents/@mindroom_code:example.org/profile"
        assert scope["raw_path"] == GET_REQUEST["path"].encode()
        assert scope["query_string"] == b"include=tools"
        assert scope[AUTHENTICATED_USER_SCOPE_KEY] == AuthenticatedMatrixUser(
            USER_ID,
            "DEVICE",
            "DEVICE",
            recipient=MatrixDeviceAddress(BOT_ID, "BOT"),
        )
        assert dict(scope["headers"]) == {b"accept": b"application/json", b"content-length": b"0"}
        assert (await receive())["body"] == b""
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json"), (b"set-cookie", b"ignored")],
            },
        )
        await send({"type": "http.response.body", "body": b'{"name":"code"}'})

    bot = make_bot(MatrixHttpTarget(app, EPOCH), paths)
    disallowed = dict.fromkeys(
        (
            "authorization",
            "cookie",
            "host",
            "origin",
            "x-forwarded-for",
            "idempotency-key",
            "content-length",
            "x-mindroom-user",
            "x-mindroom-recipient",
            "x-mindroom-recipient-device",
        ),
        "untrusted",
    )
    await bot.receive({**GET_REQUEST, "headers": {**GET_REQUEST["headers"], **disallowed}})
    assert bot.reply() == GET_RESPONSE


@pytest.mark.parametrize(
    ("status", "method", "expected"),
    [
        (204, "DELETE", NO_CONTENT),
        (205, "DELETE", {**NO_CONTENT, "status": 205}),
        (304, "GET", {**NO_CONTENT, "status": 304}),
        (200, "HEAD", {**NO_CONTENT, "status": 200}),
        (302, "GET", REDIRECT),
    ],
)
async def test_p7_response_discards_null_bodies_and_keeps_relative_redirects(
    paths: RuntimePaths,
    status: int,
    method: str,
    expected: dict,
) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        headers = [(b"location", REDIRECT["headers"]["location"].encode())] if status == 302 else []
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": b"" if status == 302 else b"discard"})

    bot = make_bot(MatrixHttpTarget(app, EPOCH), paths)
    await bot.receive(
        {
            "v": 1,
            "request_id": expected["request_id"],
            "method": method,
            "path": "/api/test",
            "epoch": EPOCH,
            "expires_at_ms": NOW,
        },
    )
    assert bot.reply() == expected


@pytest.mark.parametrize(("header", "use_mxc"), [(b"a" * 1024, False), (b"a" * 8192, True), (b"\xfc" * 2000, True)])
async def test_p8_actual_serialized_response_size_selects_inline_or_mxc(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    header: bytes,
    use_mxc: bool,
) -> None:
    payload = b"a" * MAX_INLINE_BODY_BYTES

    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-disposition", header)]})
        await send({"type": "http.response.body", "body": payload})

    upload = AsyncMock(return_value=EncryptedHttpBody.from_content(MXC_BODY))
    monkeypatch.setattr(http_receiver, "upload_encrypted_http_body", upload)
    bot = make_bot(MatrixHttpTarget(app, EPOCH), paths)
    await bot.receive(GET_REQUEST)
    reply = bot.reply()
    assert encoded_json_size(reply, ensure_ascii=True) <= MAX_ENVELOPE_JSON_BYTES
    if use_mxc:
        assert reply["body_mxc"] == MXC_BODY
        assert "body_b64" not in reply
        call = upload.await_args
        assert call is not None
        assert call.args[1] == payload
    else:
        assert base64.b64decode(reply["body_b64"]) == payload
        upload.assert_not_awaited()


@pytest.mark.usefixtures("paths", "fake_plain_member_reads")
async def test_summary_counts_answered_hello_and_http_by_route_template(tmp_path: Path) -> None:
    config = _base_config().model_copy(update={"administrators": [ALICE]})
    room = _Room(config, _paths(tmp_path), ("assistant",))
    target = MatrixHttpTarget(create_client_api_app(room.app), EPOCH)
    bot = make_bot(target, room.paths, user=ALICE)

    with capture_logs(processors=[merge_contextvars]) as logs, bound_contextvars(user_id=ALICE, room_id=API_ROOM):
        await bot.receive(HELLO_AGENT, HTTP_HELLO_REQUEST_TYPE)
        assert bot.reply(HTTP_HELLO_RESPONSE_TYPE)["request_id"] == HELLO_AGENT["request_id"]
        await bot.receive({**GET_REQUEST, "path": f"/api/rooms/{API_ROOM}/triggers"})
        assert bot.reply()["status"] == 200
        await bot.receive({**GET_REQUEST, "path": "/api/github/status"})
        assert bot.reply()["status"] == 200
        await bot.receive({**GET_REQUEST, "path": f"/api/rooms/{API_ROOM}/missing"})
        assert bot.reply()["status"] == 404
        await bot.receive({**POST_REQUEST, "epoch": "stale"})
        assert bot.reply()["error"]["code"] == "epoch_mismatch"
        await target.drain()

    [summary] = logs
    for outcome in summary["outcomes"]:
        assert sum(outcome.pop("elapsed_buckets").values()) == outcome["count"]

    outcomes = [
        {"kind": "hello", "stage": "answered", "reason": "ok"},
        {"kind": "request", "stage": "answered", "reason": "2xx", "route": "GET /api/github/status"},
        {"kind": "request", "stage": "answered", "reason": "2xx", "route": "GET /api/rooms/{room_id}/triggers"},
        {"kind": "request", "stage": "answered", "reason": "4xx", "route": "unmatched"},
        {"kind": "request", "stage": "dispatch", "reason": "epoch_mismatch"},
    ]
    assert logs == [
        {
            "event": "matrix_http_summary",
            "log_level": "info",
            "outcomes": [{**outcome, "count": 1} for outcome in outcomes],
        },
    ]


@pytest.mark.usefixtures("paths")
@pytest.mark.usefixtures("fake_plain_member_reads")
async def test_real_client_api_profile_triggers_plugins_composer_and_dictation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _base_config().model_copy(
        update={
            "administrators": [ALICE],
            "models": {"default": ModelConfig(provider="synthetic", id="test-model", tags=["local"])},
        },
    )
    room = _Room(config, _paths(tmp_path), ("assistant",))
    target = MatrixHttpTarget(create_client_api_app(room.app), EPOCH)
    bot = make_bot(target, room.paths, user=ALICE)
    provider = ScriptedProvider(steps=["Hello!"])
    monkeypatch.setattr(registry, "_build_composer_model_provider", lambda *_args, **_kwargs: provider)
    for path in (
        f"/api/rooms/{API_ROOM}/agents/{room.ids['assistant']}/profile",
        f"/api/rooms/{API_ROOM}/triggers",
        "/api/plugins",
    ):
        await bot.receive({**GET_REQUEST, "path": path})
        assert bot.reply()["status"] == 200, bot.reply()
    await bot.receive(POST_REQUEST)
    message = bot.reply()
    assert message["status"] == 200, message
    assert json.loads(base64.b64decode(message["body_b64"]))["text"] == "Hello!"

    form = httpx.Request("POST", "http://unused.test", files={"audio": ("segment.wav", _wav(), "audio/wav")})
    payload = form.read()
    assert len(payload) > MAX_INLINE_BODY_BYTES
    monkeypatch.setattr(http_receiver, "download_encrypted_http_body", AsyncMock(return_value=payload))

    async def speech(request: httpx.Request) -> httpx.Response:
        assert b"RIFF" in await request.aread()
        return httpx.Response(200, json={"text": "speech text"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(speech)) as stt:
        app_state(room.app).dictation_http_client = stt
        await bot.receive(
            mxc_request(
                path="/api/dictation/v1/transcribe",
                body_mxc={**MXC_BODY, "size": len(payload)},
                headers={"content-type": form.headers["content-type"]},
            ),
        )
    message = bot.reply()
    assert message["status"] == 200, message
    assert json.loads(base64.b64decode(message["body_b64"]))["text"] == "speech text"


async def test_asgi_response_limit_is_incremental_and_returns_transport_error(paths: RuntimePaths) -> None:
    async def app(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200})
        for _ in range(3):
            part: Message = {"type": "http.response.body", "body": bytes(MAX_MXC_BODY_BYTES // 2), "more_body": True}
            await send(part)
        pytest.fail("The third chunk exceeds the limit")

    bot = make_bot(MatrixHttpTarget(app, EPOCH), paths)
    await bot.receive(GET_REQUEST)
    assert bot.reply()["error"]["code"] == "body_too_large"
