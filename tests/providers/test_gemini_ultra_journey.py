"""Synthetic Google AI Ultra sign-in and inference; every upstream request uses MockTransport."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import webbrowser
from concurrent.futures import Future
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from threading import Thread
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from mindroom.cli import google_ai_ultra
from mindroom.cli.main import app
from mindroom.config.main import Config
from mindroom.config.personal_rooms import PersonalRoomsConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.policy import GOOGLE_AI_ULTRA_OAUTH_SERVICE
from mindroom.llm.errors import (
    STREAM_STALLED,
    AuthenticationFailed,
    InvalidRequest,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.media import Image
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, RequestOverrides, TextDelta, ToolCallReady, ToolSpec, complete
from mindroom.providers import credentials
from mindroom.providers.gemini import ultra_auth
from mindroom.providers.registry import build_model_provider
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.tool_system.worker_routing import ToolExecutionIdentity

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from click.testing import Result

    from mindroom.constants import RuntimePaths

_OWNER = "@owner:localhost"
_IDENTITY = ToolExecutionIdentity(
    channel="headless",
    requester_id=_OWNER,
    agent_name="test",
    room_id=None,
    thread_id=None,
    resolved_thread_id=None,
    session_id=None,
)
_TOOL = ToolSpec(name="read_widget", description="Read one widget", parameters={"type": "object"}, strict=None)
_USER = Message(role="user", content="Read the widget.")
_REQUEST = ModelRequest(messages=[_USER], tools=[_TOOL], overrides=RequestOverrides(transient_retries="caller"))
_SCOPE = "https://www.googleapis.com/auth/generative-language.peruserquota"
_PLACEHOLDER = "synthetic-not-a-credential"


def _digest(value: str) -> str:
    return base64.urlsafe_b64encode(hashlib.sha256(value.encode()).digest()).decode().rstrip("=")


def _frame(event: str, **fields: object) -> dict[str, Any]:
    return {"event_type": event, **fields}


def _step(index: int, kind: str, *deltas: dict[str, Any], **fields: object) -> list[dict[str, Any]]:
    return [
        _frame("step.start", index=index, step={"type": kind, **fields}),
        *(_frame("step.delta", index=index, delta=delta) for delta in deltas),
        _frame("step.stop", index=index),
    ]


def _finished(status: str = "completed") -> dict[str, Any]:
    return _frame(
        "interaction.completed",
        interaction={
            "status": status,
            "usage": {"total_input_tokens": 21, "total_output_tokens": 5, "total_thought_tokens": 3},
        },
    )


_TOOL_TURN = [
    *_step(
        0,
        "thought",
        {"type": "thought_summary", "content": {"type": "text", "text": "Look it up."}},
        {"type": "thought_signature", "signature": "opaque-test-signature"},
    ),
    *_step(
        1,
        "function_call",
        {"type": "arguments_delta", "arguments": '{"widget":'},
        {"type": "arguments_delta", "arguments": ' "🧪"}'},
        name=_TOOL.name,
        id="test_call",
        arguments={},
    ),
    _finished("requires_action"),
]
_TEXT_TURN = [*_step(0, "model_output", {"type": "text", "text": "The widget is green."}), _finished()]


class _Sse(httpx.AsyncByteStream):
    """Split JSON, multibyte text and SSE boundary lines into actual HTTP chunks."""

    def __init__(self, frames: list[dict[str, Any]], *, stall: bool = False) -> None:
        self.frames = frames
        self.stall = stall
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.frames:
            # Leading whitespace on the second line is JSON whitespace, not a frame boundary.
            frame = ("data: {\r\ndata: " + json.dumps(event, ensure_ascii=False)[1:] + "\r\n\r\n").encode()
            for index in range(0, len(frame), 3):
                yield frame[index : index + 3]
        if self.stall:
            await asyncio.Future()

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class _Journey:
    config: Config
    paths: RuntimePaths
    now: int = 123_456
    token_posts: list[str] = field(default_factory=list)
    bodies: list[dict[str, Any]] = field(default_factory=list)
    opened: list[_Sse] = field(default_factory=list)
    response_frames: list[dict[str, Any]] = field(default_factory=lambda: _TEXT_TURN)
    response_error: tuple[int, str] | None = None
    before_reply: Callable[[], None] | None = None
    read_timeout: float | None = None
    stall: bool = False
    challenge: str = ""
    device: dict[str, Any] | None = None
    token_number: int = 0
    scope: str = _SCOPE
    refresh_expires: int | None = 600
    refresh_error: tuple[int, str] | None = None

    def cli(self, command: str) -> Result:
        return CliRunner().invoke(app, ["google-ai-ultra", command], input="y\n")

    def login(self) -> None:
        result = self.cli("login")
        assert result.exit_code == 0, type(result.exception).__name__
        assert "unpaid-service data terms" in result.output

    def verify_proof(self, request: httpx.Request) -> tuple[dict[str, Any], dict[str, Any]]:
        signed = request.headers["DPoP"]
        header = jwt.get_unverified_header(signed)
        assert header["typ"] == "dpop+jwt"
        claims = jwt.decode(
            signed,
            jwt.PyJWK.from_dict(header["jwk"]),
            algorithms=["ES256"],
            options={"verify_iat": False},
        )
        assert claims["htm"] == "POST"
        assert claims["htu"] == str(request.url)
        assert claims["iat"] == self.now
        return claims, header["jwk"]

    def exchange(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://oauth2.googleapis.com/token"
        params = parse_qs(request.content.decode())
        claims, device = self.verify_proof(request)
        grant_type = params["grant_type"][0]
        assert params["client_id"] == ["synthetic-client.invalid"]
        if grant_type == "authorization_code":
            assert _digest(params["code_verifier"][0]) == self.challenge
            assert claims["jti"] == _digest(params["code"][0])
            assert params["redirect_uri"][0].startswith("http://127.0.0.1:")
            assert self.device is None or self.device != device
            self.device = device
        else:
            assert grant_type == "refresh_token"
            assert device == self.device
            assert params["refresh_token"] == [f"{_PLACEHOLDER}-refresh-{self.token_number}"]
        self.token_posts.append(grant_type)
        if grant_type == "refresh_token" and self.refresh_error is not None:
            status, code = self.refresh_error
            return httpx.Response(status, json={"error": code, "error_description": _PLACEHOLDER})
        self.token_number += 1
        return httpx.Response(
            200,
            json={
                "access_token": f"{_PLACEHOLDER}-access-{self.token_number}",
                "refresh_token": f"{_PLACEHOLDER}-refresh-{self.token_number}",
                "scope": self.scope,
                "token_type": "DPoP",
                "expires_in": 120,
                **({"refresh_token_expires_in": self.refresh_expires} if self.refresh_expires is not None else {}),
                "id_token": "not-a-valid-id-token-and-never-read",
            },
        )

    async def inference(self, request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/interactions:createPerUserQuota"
        assert "x-goog-api-key" not in request.headers
        scheme, _, access = request.headers["Authorization"].partition(" ")
        assert scheme == "DPoP"
        assert access == f"{_PLACEHOLDER}-access-{self.token_number}"
        claims, device = self.verify_proof(request)
        assert device == self.device
        assert claims["ath"] == _digest(access)
        body = json.loads(request.content)
        assert body["store"] is False
        assert body["stream"] is True
        assert body["model"] == "gemini-4-neon"
        assert "previous_interaction_id" not in body
        self.bodies.append(body)
        self.read_timeout = request.extensions["timeout"]["read"]
        if self.before_reply is not None:
            self.before_reply()
        if self.response_error:
            status, code = self.response_error
            return httpx.Response(status, json={"error": {"code": code, "message": _PLACEHOLDER}})
        stream = _Sse(self.response_frames, stall=self.stall)
        self.opened.append(stream)
        return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})


@pytest.fixture
def journey(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _synthetic_partner: None) -> _Journey:
    """Set up a local config, transport and browser replacement without accessing any ambient credentials."""
    config = Config.model_validate(
        {
            "models": {
                "default": {
                    "provider": "google",
                    "id": "gemini-4-neon",
                    "extra_kwargs": {"auth_mode": "google_ai_ultra"},
                },
                "paid": {"provider": "gemini", "id": "gemini-4-neon", "extra_kwargs": {"vertexai": False}},
                "vertex": {"provider": "google", "id": "gemini-4-neon"},
            },
            "administrators": [_OWNER],
        },
    )
    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MATRIX_HOMESERVER": "http://127.0.0.1:8008",
            "MINDROOM_CREDENTIALS_ENCRYPTION_KEY": base64.urlsafe_b64encode(b"x" * 32).decode(),
            "GOOGLE_API_KEY": _PLACEHOLDER,
            "GOOGLE_GENAI_USE_VERTEXAI": "true",
            "GOOGLE_GEMINI_BASE_URL": "https://example.invalid",
        },
    )
    state = _Journey(config, paths)
    monkeypatch.setattr(ultra_auth, "time", SimpleNamespace(time=lambda: state.now))
    monkeypatch.setattr(google_ai_ultra, "activate_cli_runtime", lambda: paths)
    monkeypatch.setattr(google_ai_ultra, "load_config_quiet", lambda _paths: config)
    return state


@pytest.fixture
def offline(journey: _Journey, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Journey]:
    """Mock Google HTTP at the client constructor and simulate a browser opening only the local callback."""
    sync_client, async_client = httpx.Client, httpx.AsyncClient
    callback_checks: list[Future[list[int]]] = []

    def sync(*, trust_env: bool, follow_redirects: bool, timeout: int) -> httpx.Client:
        assert not trust_env
        assert not follow_redirects
        return sync_client(transport=httpx.MockTransport(journey.exchange), timeout=timeout, trust_env=trust_env)

    def async_(*, trust_env: bool, follow_redirects: bool, timeout: int | httpx.Timeout) -> httpx.AsyncClient:
        assert not trust_env
        assert not follow_redirects
        return async_client(transport=httpx.MockTransport(journey.inference), timeout=timeout, trust_env=trust_env)

    def open_browser(url: str) -> bool:
        result: Future[list[int]] = Future()
        callback_checks.append(result)
        params = parse_qs(urlsplit(url).query)
        redirect, state = params["redirect_uri"][0], params["state"][0]
        assert params["code_challenge_method"] == ["S256"]
        assert params["scope"] == [_SCOPE]
        assert urlsplit(redirect).hostname == "127.0.0.1"
        journey.challenge = params["code_challenge"][0]

        def callback() -> None:
            try:
                with sync_client(trust_env=False, timeout=4) as client:
                    wrong = client.get(redirect, params={"state": "wrong", "code": "not-the-code"})
                    right = client.get(redirect, params={"state": state, "code": "temporary-synthetic-code"})
                result.set_result([wrong.status_code, right.status_code])
            except Exception as exc:  # Forward failures to the calling test.
                result.set_exception(exc)

        Thread(target=callback, daemon=True).start()
        return True

    monkeypatch.setattr(httpx, "Client", sync)
    monkeypatch.setattr(httpx, "AsyncClient", async_)
    monkeypatch.setattr(webbrowser, "open", open_browser)
    yield journey
    for result in callback_checks:
        assert result.result(timeout=5) == [400, 200]


@pytest.mark.asyncio
async def test_login_refresh_and_stateless_tool_replay(offline: _Journey) -> None:
    config, paths = offline.config, offline.paths
    offline.login()
    assert offline.cli("status").output == "Signed in locally.\n"
    login = ultra_auth.OwnerLogin.open(config, paths)
    payload = login.store.get_credentials_path(GOOGLE_AI_ULTRA_OAUTH_SERVICE).read_bytes()
    assert b"PRIVATE KEY" not in payload
    assert _PLACEHOLDER.encode() not in payload
    assert credentials.model_api_key(config.models["default"], paths) is None
    assert not credentials.gemini_uses_vertexai(config.models["default"], paths)
    assert credentials.gemini_uses_vertexai(config.models["vertex"], paths)
    assert not credentials.gemini_uses_vertexai(config.models["paid"], paths)
    provider = build_model_provider(config, paths, execution_identity=_IDENTITY)

    offline.response_frames = _TOOL_TURN
    turn = await complete(provider, _REQUEST)
    assert turn.stop_reason == "tool_use"
    assert turn.usage.tokens.output_tokens == 8
    assert turn.usage.tokens.reasoning_tokens == 3
    assert json.loads(turn.tool_calls[0]["function"]["arguments"]) == {"widget": "🧪"}
    tool = Message(role="tool", tool_name=_TOOL.name, tool_call_id="test_call", content="green")
    follow_up = replace(_REQUEST, messages=[_USER, turn.message, tool])

    offline.now += 100
    offline.response_frames = _TEXT_TURN
    second, _ = await asyncio.gather(complete(provider, follow_up), complete(provider, follow_up))
    assert second.content == "The widget is green."
    assert offline.token_posts == ["authorization_code", "refresh_token"]
    assert [step["type"] for step in offline.bodies[-1]["input"]] == [
        "user_input",
        "thought",
        "function_call",
        "function_result",
    ]
    assert offline.bodies[-1]["input"][1]["signature"] == "opaque-test-signature"
    assert offline.bodies[-1]["input"][-1]["result"] == "green"

    assert offline.cli("logout").exit_code == 0
    assert offline.cli("status").output == "Not signed in.\n"
    offline.login()
    with pytest.raises(AuthenticationFailed, match="Reconnect"):
        await complete(provider, follow_up)
    assert len(offline.bodies) == 3
    new_provider = build_model_provider(config, paths, execution_identity=_IDENTITY)
    await complete(new_provider, follow_up)
    assert [step["type"] for step in offline.bodies[-1]["input"]] == ["user_input"]


def test_missing_scope_never_publishes_login(offline: _Journey) -> None:
    offline.scope = "invented-other-scope"
    result = offline.cli("login")
    assert result.exit_code == 1
    assert _PLACEHOLDER not in result.output
    assert offline.cli("status").output == "Not signed in.\n"


@pytest.mark.parametrize(
    "context",
    ["anonymous", "other", "api", "worker", "tenant", "hosted", "personal", "multiple", "bot"],
)
def test_unauthorized_request_does_not_open_store(
    journey: _Journey,
    monkeypatch: pytest.MonkeyPatch,
    context: str,
) -> None:
    store = Mock(side_effect=AssertionError("Unexpected credential access"))
    monkeypatch.setattr(ultra_auth, "encrypted_primary_requester_store", store)
    config, paths, identity = journey.config, journey.paths, _IDENTITY
    match context:
        case "anonymous":
            identity = None
        case "other":
            identity = replace(_IDENTITY, requester_id="@other:localhost")
        case "api":
            identity = replace(_IDENTITY, channel="openai_compat")
        case "worker" | "tenant" | "hosted":
            flag = {
                "worker": ("MINDROOM_SANDBOX_RUNNER_MODE", "true"),
                "tenant": ("CUSTOMER_ID", "fixture"),
                "hosted": ("MATRIX_HOMESERVER", "https://example.invalid"),
            }[context]
            paths = replace(paths, process_env={**paths.process_env, flag[0]: flag[1]})
        case "personal":
            config = config.model_copy(
                update={"personal_rooms": PersonalRoomsConfig(agent="test", onboarding_rooms=["x"])},
            )
        case "multiple":
            config = config.model_copy(update={"administrators": [_OWNER, "@other:localhost"]})
        case "bot":
            config = config.model_copy(update={"bot_accounts": {_OWNER: object()}})
    with pytest.raises(AuthenticationFailed):
        build_model_provider(config, paths, execution_identity=identity)
    store.assert_not_called()


@pytest.mark.asyncio
async def test_retained_provider_denies_reload_and_media(offline: _Journey) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    config = offline.config.model_copy(update={"administrators": ["@other:localhost"]})
    with live_config_context(lambda: config), pytest.raises(AuthenticationFailed):
        await complete(provider, _REQUEST)
    paid = offline.config.model_copy(update={"models": {"default": offline.config.models["paid"]}})
    with live_config_context(lambda: paid), pytest.raises(AuthenticationFailed, match="route or its owner changed"):
        await complete(provider, _REQUEST)
    message = replace(_USER, images=[Image(url="https://never-fetch.invalid/image.jpg")])
    with pytest.raises(InvalidRequest, match="does not support media"):
        await complete(provider, replace(_REQUEST, messages=[message]))
    with pytest.raises(InvalidRequest, match="does not support structured output"):
        await complete(provider, replace(_REQUEST, output_schema=BaseModel))
    assert not offline.bodies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "code", "expected", "message"),
    [
        (401, "", AuthenticationFailed, "reconnect locally"),
        (403, "", InvalidRequest, "not eligible"),
        (429, "subscription_allowance_exhausted", ProviderError, "allowance exhausted"),
        (429, "rate_limit_exceeded", RateLimited, "temporarily throttled"),
        (429, "unverified", ProviderError, "quota or rate limit"),
        (302, "", InvalidRequest, "rejected the interaction"),
    ],
)
async def test_safe_upstream_errors(
    offline: _Journey,
    status: int,
    code: str,
    expected: type[ProviderError],
    message: str,
) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    offline.response_error = (status, code)
    with pytest.raises(expected, match=message) as error:
        await complete(provider, _REQUEST)
    assert type(error.value) is expected
    assert _PLACEHOLDER not in str(error.value)
    assert len(offline.bodies) == 1
    expected_local_status = "Not signed in." if status == 401 else "Signed in locally."
    assert offline.cli("status").output.strip() == expected_local_status


@pytest.mark.asyncio
async def test_truncation_and_cancellation_never_complete_tool_call(offline: _Journey) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    offline.response_frames = _TOOL_TURN[:-1]  # Both steps stopped, but no terminal interaction event.

    async def drain() -> None:
        async for event in provider.stream(_REQUEST):
            assert not isinstance(event, ToolCallReady)

    with pytest.raises(ProviderUnavailable):
        await drain()
    assert offline.opened[-1].closed

    offline.response_frames = _TEXT_TURN
    async with aclosing(provider.stream(_REQUEST)) as stream:
        async for event in stream:
            if isinstance(event, TextDelta):
                break
    assert offline.opened[-1].closed


@pytest.mark.asyncio
async def test_expired_grant_requires_local_reconnect(offline: _Journey) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    offline.now += 601
    assert offline.cli("status").output == "Sign-in expired; reconnect locally.\n"
    with pytest.raises(AuthenticationFailed, match="Reconnect"):
        await complete(provider, _REQUEST)
    assert offline.token_posts == ["authorization_code"]
    assert not offline.bodies


@pytest.mark.asyncio
async def test_error_frame_does_not_complete_or_leak(offline: _Journey) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    offline.response_frames = [
        *_TEXT_TURN[:-1],
        _frame("error", error={"code": "subscription_allowance_exhausted", "message": _PLACEHOLDER}),
    ]
    with pytest.raises(ProviderError, match="allowance exhausted") as error:
        await complete(provider, _REQUEST)
    assert _PLACEHOLDER not in str(error.value)
    assert offline.opened[-1].closed


@pytest.mark.asyncio
@pytest.mark.parametrize("concurrent_change", ["none", "login", "refresh"])
async def test_401_invalidates_only_the_rejected_grant(offline: _Journey, concurrent_change: str) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    login = ultra_auth.OwnerLogin.open(offline.config, offline.paths)
    generation = login.generation()
    assert generation is not None

    def rotate() -> None:
        offline.now += 100
        login.inference_authorization(generation, "https://example.invalid")

    offline.before_reply = {"none": None, "login": offline.login, "refresh": rotate}[concurrent_change]
    offline.response_error = (401, "")
    with pytest.raises(AuthenticationFailed, match="reconnect locally"):
        await complete(provider, _REQUEST)
    if concurrent_change == "none":
        assert login.generation() is None
        with pytest.raises(AuthenticationFailed, match="Reconnect"):
            await complete(provider, _REQUEST)
        assert len(offline.bodies) == 1
    else:
        assert login.generation() is not None
        assert (login.generation() == generation) is (concurrent_change == "refresh")
        offline.before_reply = None
        offline.response_error = None
        refreshed = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
        assert (await complete(refreshed, _REQUEST)).content == "The widget is green."


@pytest.mark.asyncio
async def test_validates_login_before_on_send_and_again_after(offline: _Journey) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    attempted: list[str] = []

    async def on_send(_body: object) -> None:
        attempted.append("attempted")
        assert offline.cli("logout").exit_code == 0

    request = replace(_REQUEST, on_send=on_send)
    with pytest.raises(AuthenticationFailed, match="Reconnect"):
        await complete(provider, request)
    assert attempted == ["attempted"]
    with pytest.raises(AuthenticationFailed, match="Reconnect"):
        await complete(provider, request)
    assert attempted == ["attempted"]
    assert not offline.bodies


@pytest.mark.asyncio
async def test_stream_leaves_reads_to_the_pipeline_guard(offline: _Journey) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    assert (await complete(provider, _REQUEST)).content == "The widget is green."
    assert offline.read_timeout is None

    offline.config.models["default"] = offline.config.models["default"].model_copy(
        update={"stream_idle_timeout_seconds": 1},
    )
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    offline.response_frames = _TEXT_TURN[:-1]
    offline.stall = True
    with pytest.raises(ProviderUnavailable) as error:
        await complete(provider, replace(_REQUEST, overrides=RequestOverrides()))
    assert error.value.code == STREAM_STALLED
    assert len(offline.bodies) == 2  # No retry after emitting text.
    assert offline.opened[-1].closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "fragments"),
    [
        (None, []),
        ([], []),
        ("{}", []),
        ({}, ["{}", None]),
        ({}, ["{}", {}]),
        ({}, ["[]"]),
        ({}, ['{"bad":NaN}']),
        ({}, ['{"duplicate":1,"duplicate":2}']),
        ({"first": 1}, ['{"second":2}']),
    ],
)
async def test_malformed_tool_arguments_never_become_ready(
    offline: _Journey,
    arguments: object,
    fragments: list[object],
) -> None:
    offline.login()
    provider = build_model_provider(offline.config, offline.paths, execution_identity=_IDENTITY)
    offline.response_frames = [
        *_step(0, "function_call", id="valid", name=_TOOL.name, arguments={}),
        *_step(
            1,
            "function_call",
            *({"type": "arguments_delta", "arguments": part} for part in fragments),
            id="invalid",
            name=_TOOL.name,
            arguments=arguments,
        ),
        _finished("requires_action"),
    ]

    async def drain() -> None:
        async with aclosing(provider.stream(_REQUEST)) as stream:
            async for event in stream:
                assert not isinstance(event, ToolCallReady)

    with pytest.raises(ProviderError):
        await drain()
