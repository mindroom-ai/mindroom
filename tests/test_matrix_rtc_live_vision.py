"""The voice delegate's screen is a one-shot wire input, not part of a conversation."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import replace
from io import BytesIO
from typing import TYPE_CHECKING, cast

import httpx
import httpx2
import pytest
from PIL import Image as PillowImage
from structlog.testing import capture_logs

from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    TOKENS_PER_MINUTE,
    TRANSPORT_TIMEOUT,
    ContextWindowExceeded,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.live_vision import LiveVision, live_image_seen, live_tool_scope
from mindroom.llm.media import Image
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, NativeCompactionReplay, RequestOverrides
from mindroom.matrix_rtc.call_tools import build_call_tools
from mindroom.matrix_rtc.screen_share import verified_caller_turn
from mindroom.providers.openai.responses import ResponsesAdapter
from tests.providers.bare_adapter import completed, drain
from tests.providers.golden_support import pipeline_provider, responses_events, sse_response
from tests.providers.openai_family_support import openai_family_adapter
from tests.runtime_fixture_helpers import test_runtime_paths
from tests.support.turn_mocks import install_model_providers
from tests.test_matrix_rtc_call_tools import (
    AGENT,
    REQUESTER,
    _authorized_call_operation,
    _bound_tool_context,
    _ollama_config,
    _tool_support,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.runtime_context import ToolRuntimeSupport
    from tests.providers.golden_support import SentRequest


def _synthetic_jpeg() -> bytes:
    data = BytesIO()
    PillowImage.new("RGB", (16, 10), "blue").save(data, format="JPEG", comment=b"synthetic-screen-sentinel")
    return data.getvalue()


_JPEG = _synthetic_jpeg()
_ENCODED = base64.b64encode(_JPEG).decode()
_OPENAI = {"provider": "openai", "api": "responses", "id": "gpt-6.3-astra", "api_key": "test"}
_CODEX = {"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": {"codex_home": "<codex_home>"}}


def _image() -> Image:
    return Image(content=_JPEG, mime_type="image/jpeg")


def _reply() -> httpx.Response:
    item = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "A chart."}]}
    return sse_response(responses_events({"status": "completed", "id": "test", "output": [item]}))


def _assert_private(tmp_path: Path, *records: object) -> None:
    assert _ENCODED not in repr(records)
    assert "synthetic-screen-sentinel" not in repr(records)
    assert list(tmp_path.rglob("llm-requests-*.jsonl")), "exercise enabled request capture"
    for path in tmp_path.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert _ENCODED.encode() not in data, path
            assert _JPEG not in data, path


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_OPENAI, _CODEX])
async def test_only_one_wire_dispatch_receives_pixels_even_with_debug_logs(
    model: dict[str, object],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An isolated SDK call sees an image, but debug telemetry, a retry and retained tasks do not."""
    sent: list[bytes] = []

    def respond(request: SentRequest) -> httpx.Response:
        assert not live_image_seen("turn")
        assert int(request.headers["content-length"]) == len(request.content)
        assert "transfer-encoding" not in request.headers
        sent.append(request.content)
        return _reply()

    provider = pipeline_provider(openai_family_adapter(model, tmp_path, respond), log_dir=tmp_path)
    assert provider.capabilities.live_screen
    user = Message(role="user", content="What is visible?")
    request = ModelRequest(messages=[user], live_vision=LiveVision("turn", _image))
    with caplog.at_level(logging.DEBUG), capture_logs() as logs:
        answer = completed(await drain(provider, request))
        retry = completed(await drain(provider, request))
    first = json.loads(sent[0])
    assert first["input"][-1]["content"][-1] == {
        "type": "input_image",
        "image_url": f"data:image/jpeg;base64,{_ENCODED}",
    }
    assert first["store"] is False
    assert "prompt_cache_retention" not in first
    assert first.get("prompt_cache_options") == ({"mode": "explicit"} if model == _OPENAI else None)
    assert "context_management" not in first
    assert _ENCODED.encode() not in sent[1]
    assert answer.live_image_received
    assert not retry.live_image_received
    assert answer.message.meta.native_compaction is None
    assert not live_image_seen("turn")
    with live_tool_scope(request.live_vision, received=answer.live_image_received):
        assert live_image_seen("turn")
        assert not live_image_seen("child")

        async def inherited() -> bool:
            return live_image_seen("turn")

        child = asyncio.create_task(inherited())
    assert not await child
    assert not live_image_seen("turn")
    _assert_private(tmp_path, answer, retry, request, user.to_dict(), logs, caplog.text)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["fallback", "stale", "proxy", "malformed", "warm", "compact", "stop"])
async def test_screen_omitted_before_dispatch(case: str, tmp_path: Path) -> None:
    """Inactive, redirected, untrusted or non-conversational attempts must stay text-only."""
    sent: list[bytes] = []
    active = True

    def respond(request: SentRequest) -> httpx.Response:
        sent.append(request.content)
        return _reply()

    async def on_send(_body: object) -> None:
        nonlocal active
        active = case != "stale"

    def current() -> Image | None:
        nonlocal active
        if case == "stop" and active:
            active = False  # revoked while the JSON body is encoded
            return _image()
        if case == "malformed":
            return Image(url="https://example.invalid/not-a-live-frame")
        return _image() if active else None

    model: dict[str, object] = dict(_OPENAI)
    if case == "proxy":
        model["extra_kwargs"] = {"base_url": "https://example.invalid/v1"}
    provider = pipeline_provider(openai_family_adapter(model, tmp_path, respond), log_dir=tmp_path)
    if case == "proxy":
        assert not provider.capabilities.live_screen
    request = ModelRequest(
        messages=[Message(role="user", content="Help")],
        live_vision=LiveVision("turn", current),
        on_send=on_send,
        fallback_model="backup" if case == "fallback" else None,
    )
    if case == "compact":
        request = replace(request, native_compaction=NativeCompactionReplay(route="direct", threshold=4096))
    if case == "warm":
        request = replace(request, overrides=replace(request.overrides, warm_cache_only=True))
    assert not completed(await drain(provider, request)).live_image_received
    assert len(sent) == 1
    assert b"input_image" not in sent[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"generate": False},
        {"prompt_cache_options": {"prewarm": True}},
        {"prompt_cache_options": {"ttl": "12h"}},
        {"prompt_cache_retention": "24h"},
        {"model": "gpt-4.1"},
        {"store": True},
    ],
)
async def test_ineligible_requests_neither_advertise_nor_send_screens(body: dict[str, object], tmp_path: Path) -> None:
    """Check the SDK's final body, including overrides passed through extra_body."""
    model = {**_OPENAI, "extra_kwargs": {"extra_body": body}}

    def respond(request: SentRequest) -> httpx.Response:
        assert body.items() <= json.loads(request.content).items()
        assert b"input_image" not in request.content
        return _reply()

    request = ModelRequest(messages=[Message(role="user", content="Help")], live_vision=LiveVision("turn", _image))
    adapter = openai_family_adapter(model, tmp_path, respond)
    assert not adapter.capabilities.live_screen
    assert not completed(await drain(adapter, request)).live_image_received


@pytest.mark.asyncio
async def test_stop_while_connecting_fences_first_body_read(tmp_path: Path) -> None:
    """Pause inside HTTP dispatch, after serialization but before MockTransport reads the request."""
    connecting, resume = asyncio.Event(), asyncio.Event()
    active = True

    async def stall(_request: httpx2.Request) -> None:
        connecting.set()
        await resume.wait()

    adapter = openai_family_adapter(_OPENAI, tmp_path, lambda _: pytest.fail("revoked body reached transport"))
    assert isinstance(adapter, ResponsesAdapter)
    client = await adapter.clients.client()
    client._client.event_hooks["request"].append(stall)
    vision = LiveVision("turn", lambda: _image() if active else None)
    task = asyncio.create_task(drain(adapter, ModelRequest(messages=[], live_vision=vision)))
    await asyncio.wait_for(connecting.wait(), 5)
    active = False
    resume.set()
    with pytest.raises(ProviderError) as error:
        await task
    assert not error.value.retryable
    assert error.value.__context__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["rejection", "stream", "malformed", "redirect", "timeout", "rate-limit", "outage"])
async def test_provider_echo_on_rejection_never_enters_logs(
    case: str,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Neither SDK diagnostics nor the exposed error should include a quoted request."""
    attempts = []

    def reject(request: SentRequest) -> httpx.Response:
        attempts.append(request.url)
        if len(attempts) > 1:
            assert _ENCODED.encode() not in request.content
            return _reply()
        assert _ENCODED.encode() in request.content
        if case == "stream":
            return sse_response([{"type": "response.failed", "response": {"error": {"message": _ENCODED}}}])
        if case == "malformed":
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=f"data: {_ENCODED}\n\n")
        if case == "redirect":
            return httpx.Response(307, headers={"location": "https://example.invalid/redirect"})
        if case == "timeout":
            raise httpx2.WriteTimeout(_ENCODED)
        status = {"rate-limit": 429, "outage": 503}.get(case, 400)
        return httpx.Response(status, json={"error": {"message": _ENCODED}})

    provider = pipeline_provider(openai_family_adapter(_OPENAI, tmp_path, reject), log_dir=tmp_path)
    request = ModelRequest(
        messages=[Message(role="user", content="Help")],
        live_vision=LiveVision("turn", _image),
        overrides=RequestOverrides(transient_retries="caller"),
    )
    with caplog.at_level(logging.DEBUG), capture_logs() as logs:
        with pytest.raises(ProviderError) as error:
            await drain(provider, request)
        assert len(attempts) == 1
        if error.value.retryable:
            assert not completed(await drain(provider, request)).live_image_received
    if case == "rate-limit":
        assert isinstance(error.value, RateLimited)
        assert error.value.status_code == 429
    elif case in {"timeout", "outage"}:
        assert isinstance(error.value, ProviderUnavailable)
        assert error.value.code == TRANSPORT_TIMEOUT if case == "timeout" else error.value.status_code == 503
    assert error.value.__cause__ is error.value.__context__ is None
    _assert_private(tmp_path, error.value, logs, caplog.text)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "fields", "marker"),
    [
        (_CODEX, {"type": "usage_limit_reached", "code": _ENCODED}, QUOTA_EXHAUSTED),
        (_OPENAI, {"code": "insufficient_quota", "type": _ENCODED}, QUOTA_EXHAUSTED),
        (_OPENAI, {"code": "rate_limit_exceeded", "type": "requests"}, None),
        (_CODEX, {"message": "The usage limit has been reached"}, QUOTA_EXHAUSTED),
        (
            _OPENAI,
            {
                "code": "rate_limit_exceeded",
                "type": "tokens",
                "message": "Request too large for gpt-6-astra in organization org-test on tokens per min (TPM): "
                "Limit 30000, Requested 50000.",
            },
            TOKENS_PER_MINUTE,
        ),
    ],
    ids=["codex-limit", "openai-quota", "throttle", "codex-wording", "oversize-tpm"],
)
async def test_screen_limits_keep_only_safe_retry_signals(
    model: dict[str, object],
    fields: dict[str, str],
    marker: str | None,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The ordinary pipeline retries only a real throttle, text-only and after the given delay."""
    codex = model == _CODEX
    sends: list[bool] = []

    def reject(request: SentRequest) -> httpx.Response:
        sends.append(_ENCODED.encode() in request.content)
        if len(sends) > 1:
            return _reply()
        headers = {"x-request-id": _ENCODED, "retry-after": _ENCODED if codex else "0.012"}
        error = {**fields, "message": f"{fields.get('message', '')} {_ENCODED}", "resets_in_seconds": 91}
        return httpx.Response(429, headers=headers, json={"error": error})

    provider = pipeline_provider(openai_family_adapter(model, tmp_path, reject), log_dir=tmp_path)
    request = ModelRequest(messages=[Message(role="user", content="Help")], live_vision=LiveVision("turn", _image))
    with caplog.at_level(logging.DEBUG), capture_logs() as logs:
        if marker is None:
            assert not completed(await drain(provider, request)).live_image_received
            assert sends == [True, False]
            assert [e["delay_seconds"] for e in logs if e["event"] == "provider_request_retried"] == [0.012]
        else:
            with pytest.raises(ProviderError) as failure:
                await drain(provider, request)
            assert sends == [True]
            assert type(failure.value) is (ContextWindowExceeded if marker == TOKENS_PER_MINUTE else ProviderError)
            assert failure.value.code == marker
            assert failure.value.status_code == 429
            assert not failure.value.retryable
            assert failure.value.retry_after_seconds == (91 if codex else 0.012)
            assert failure.value.__cause__ is failure.value.__context__ is None
            _assert_private(tmp_path, failure.value, vars(failure.value))
    _assert_private(tmp_path, logs, caplog.text)


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [False, True])
async def test_delegated_call_receipt_is_limited_to_the_answering_batch(
    tmp_path: Path,
    verified: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Go through real call admission, AI run storage, Responses, dispatch, and a follow-up without another frame."""
    paths = test_runtime_paths(tmp_path)
    config = _ollama_config(paths, tools=["desktop", "calculator"], include_default_tools=False, memory_backend="none")
    sent: list[bytes] = []
    observed: list[bool] = []

    def current(room_id: str, requester_id: str) -> Image:
        assert (room_id, requester_id) == ("!room:example.org", REQUESTER)
        return _image()

    def change_rate(_rate: float) -> None:
        observed.append(live_image_seen(_bound_tool_context().turn_id))

    def respond(request: SentRequest) -> httpx.Response:
        sent.append(request.content)
        if len(sent) > 2:
            return _reply()
        item = {
            "type": "function_call",
            "id": f"fc_{len(sent)}",
            "call_id": f"call_{len(sent)}",
            "name": "set_speaking_rate",
            "arguments": json.dumps({"rate": len(sent) * 0.5}),
        }
        return sse_response(responses_events({"status": "completed", "id": "test", "output": [item]}))

    monkeypatch.setattr("mindroom.matrix_rtc.call_tools.current_screen_image", current)
    provider = pipeline_provider(openai_family_adapter(_OPENAI, tmp_path, respond), log_dir=tmp_path)
    install_model_providers(monkeypatch, {"default": provider})
    tooling = await build_call_tools(
        agent_name=AGENT,
        config=config,
        runtime_paths=paths,
        tool_support=cast("ToolRuntimeSupport", _tool_support(config, paths)),
        room_id="!room:example.org",
        requester_id=REQUESTER,
        authorize_operation=_authorized_call_operation,
        enable_responder=True,
        reconcile_spoken_response=False,
        set_speaking_rate=change_rate,
        speaking_rate_bounds=(0.25, 1.5),
    )
    assert tooling.responder is not None
    assert tooling.close is not None
    try:
        token = verified_caller_turn.set(verified)
        try:
            result = await tooling.responder("Could you speak a bit faster?" if verified else "What is visible?", None)
        finally:
            verified_caller_turn.reset(token)
    finally:
        await tooling.close()
    assert result.text == "A chart."
    assert observed == [True, False]
    assert (b"independently and unambiguously request" in sent[0]) == verified
    names = {tool.get("name") for tool in json.loads(sent[0])["tools"]}
    assert {"calculate", "set_speaking_rate"} <= names
    assert ("desktop_read" in names) != verified
    assert ("desktop_control" in names) != verified
    if verified:
        assert b"Could you speak a bit faster?" in sent[0]
    assert [_ENCODED.encode() in body for body in sent] == [True, False, False]
    _assert_private(tmp_path, result)
