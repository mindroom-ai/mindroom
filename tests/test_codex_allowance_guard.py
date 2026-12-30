"""Exercise included-usage admission on the actual Codex dispatch path, with both HTTP endpoints mocked."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import pytest
import pytest_asyncio

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.summarizer import SummaryModel, summarize_chunk
from mindroom.history.summary_call import generate_compaction_summary
from mindroom.history.summary_fork import compaction_fork_request
from mindroom.llm.errors import (
    CODEX_INCLUDED_USAGE_BLOCKED,
    CODEX_INCLUDED_USAGE_EXHAUSTED,
    QUOTA_EXHAUSTED,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    fails_over,
)
from mindroom.llm.media import Image
from mindroom.llm.messages import Message
from mindroom.llm.provider import AttemptDeadlineError, ModelSelected, RequestOverrides, TurnCompleted, complete
from mindroom.providers import model_http_client, registry
from mindroom.providers.openai import codex_usage, responses
from mindroom.providers.openai.codex_auth import (
    codex_login_owner,
    user_codex_home,
    write_codex_auth,
)
from mindroom.providers.openai.codex_login import CODEX_LOGINS
from mindroom.providers.pipeline import fallback as fallback_stage
from mindroom.providers.pipeline import stream_guard
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from mindroom.usage import codex_quota, limit_store
from mindroom.usage.codex_connections import CodexUsageReader
from tests.agent_loop.helpers import echo, run_loop, spec, toolkit
from tests.history_helpers import _completed_run, _summarizer
from tests.providers.golden_support import PacedBytes, encoded_response, httpx2_transport, sse_response
from tests.providers.openai_family_support import unsigned_jwt
from tests.providers.test_openai_family_wire import _completed, _item_event, _responses_reply, _text_events
from tests.test_codex_user_auth import _ALICE, _REQUEST, _encrypted_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider

_EXTRA = {"auth_scope": "user", "connection": "work", "require_included_usage": True}
_WINDOW = {"used_percent": 100, "limit_window_seconds": 604800, "reset_after_seconds": 60, "reset_at": 2000000000}
_ALLOWED = {"allowed": True, "limit_reached": False, "primary_window": None, "secondary_window": _WINDOW}
_DENIED = {**_ALLOWED, "allowed": False, "limit_reached": True, "secondary_window": {**_WINDOW, "used_percent": 0}}
_EXTRA_LIMIT = {"limit_name": "Other Codex limit", "metered_feature": "other", "rate_limit": _ALLOWED}
_PAYLOAD = {"plan_type": "pro", "account_id": "acct-work", "rate_limit": _ALLOWED}
_SAFE_WINDOW = {**_WINDOW, "used_percent": 12}
_SAFE_LIMIT = {**_ALLOWED, "primary_window": _SAFE_WINDOW, "secondary_window": None}
_SAFE_PAYLOAD = _PAYLOAD | {"rate_limit": _SAFE_LIMIT}
_HEADERS = {
    "x-codex-primary-used-percent": "17",
    "x-codex-primary-window-minutes": "10080",
    "x-codex-primary-reset-at": str(_WINDOW["reset_at"]),
    "x-codex-secondary-used-percent": "0",
    "x-codex-secondary-window-minutes": "0",
    "x-codex-active-limit": "premium",
    "X-Codex-Plan-Type": " Pro ",
}


@dataclass
class _Traffic:
    usage: list[httpx.Response | httpx.HTTPError | asyncio.Event | Callable[[], Awaitable[httpx.Response]]] = field(
        default_factory=list,
    )
    replies: list[httpx.Response] = field(default_factory=list)
    checks: list[httpx.Request] = field(default_factory=list)
    sends: list[httpx2.Request] = field(default_factory=list)
    allow_api: bool = False
    order: list[str] = field(default_factory=list)

    def hold_usage(self, payload: object, *, status: int = 200) -> tuple[asyncio.Event, asyncio.Event]:
        started, release = asyncio.Event(), asyncio.Event()

        async def read() -> httpx.Response:
            started.set()
            await release.wait()
            return httpx.Response(status, json=payload)

        self.usage.append(read)
        return started, release


@pytest.fixture(autouse=True)
def _clear_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    codex_usage._clear_allowance_cache()
    limit_store._clear()
    monkeypatch.setattr(fallback_stage, "_COOLDOWN_UNTIL", {})
    monkeypatch.setattr(fallback_stage, "_EXHAUSTION_UNTIL", {})


def _model(extra: dict[str, object], **kwargs: object) -> ModelConfig:
    return ModelConfig.model_validate({"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": extra, **kwargs})


def _guarded_provider(paths: RuntimePaths, **model_kwargs: object) -> ModelProvider:
    return _usage_provider(paths, _EXTRA, **model_kwargs)


def _usage_provider(paths: RuntimePaths, extra: dict[str, object], **model_kwargs: object) -> ModelProvider:
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    config = Config(models={"default": _model(extra, **model_kwargs)})
    return registry.build_model_provider(config, paths, execution_identity=identity)


_WEEKLY_DENIAL = _PAYLOAD | {"rate_limit": _DENIED | {"secondary_window": _WINDOW | {"reset_after_seconds": 604_800}}}

_API_MODEL = ModelConfig(provider="openrouter", id="anthropic/example", api="responses", api_key="test-key")


def _provider_with_fallbacks(paths: RuntimePaths, *, second_login: bool = False, guarded: bool = True) -> ModelProvider:
    primary = _model(_EXTRA | {"require_included_usage": guarded}, fallbacks=["work-2" if second_login else "api"])
    models = {"default": primary, "api": _API_MODEL}
    if second_login:
        models["work-2"] = _model(_EXTRA | {"connection": "work-2"}, fallbacks=["api"])
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    return registry.build_model_provider(Config(models=models), paths, execution_identity=identity)


def _login(
    paths: RuntimePaths,
    connection: str,
    *,
    subject: str | None = None,
    refreshable: bool = True,
    account_id: str | None = None,
) -> str:
    token = unsigned_jwt({"exp": 4102444800, "sub": subject or connection})
    write_codex_auth(
        user_codex_home(paths.storage_root, _ALICE, connection),
        {
            "auth_mode": "chatgpt",
            "tokens": {
                "access_token": token,
                "account_id": account_id or f"acct-{connection}",
                "refresh_token": "fake-refresh" if refreshable else None,
            },
        },
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    return f"Bearer {token}"


def _signed_in_paths(tmp_path: Path) -> RuntimePaths:
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    return paths


def _reply(headers: dict[str, str] | None = None) -> httpx.Response:
    reply = encoded_response(_responses_reply(*_text_events("Answered"), _completed()))
    if headers is not None:
        reply.headers.update(headers)
    return reply


def _fake_clock(mp: pytest.MonkeyPatch, wall_time: float) -> tuple[list[float], list[float]]:
    wall, mono = [wall_time], [100.0]
    clock = SimpleNamespace(time=lambda: wall[0], monotonic=lambda: mono[0])
    mp.setattr(codex_usage, "time", clock)
    mp.setattr(fallback_stage, "time", clock)
    return wall, mono


@pytest_asyncio.fixture
async def traffic(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_Traffic]:
    """Record real SDK sends and usage probes without contacting either endpoint."""
    calls = _Traffic()

    async def check(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "https://chatgpt.com/backend-api/wham/usage"
        calls.checks.append(request)
        calls.order.append("usage")
        answer = calls.usage.pop(0)
        if isinstance(answer, httpx.HTTPError):
            raise answer
        if isinstance(answer, asyncio.Event):
            answer.set()
            return await asyncio.Future[httpx.Response]()  # Stall until the check is cancelled.
        return answer if isinstance(answer, httpx.Response) else await answer()

    class UsageClient(httpx.AsyncClient):
        def __init__(self, *, timeout: float, follow_redirects: bool) -> None:
            super().__init__(timeout=timeout, follow_redirects=follow_redirects, transport=httpx.MockTransport(check))

    def send(request: httpx2.Request) -> httpx.Response:
        allowed = {"https://chatgpt.com/backend-api/codex/responses"}
        if calls.allow_api:
            allowed.add("https://openrouter.ai/api/v1/responses")
        assert str(request.url) in allowed
        calls.order.append(request.url.host)
        calls.sends.append(request)
        return calls.replies.pop(0) if calls.replies else answer

    answer = _reply()
    monkeypatch.setattr(httpx, "AsyncClient", UsageClient)
    async with httpx2.AsyncClient(transport=httpx2_transport(send), follow_redirects=True) as client:
        monkeypatch.setattr(model_http_client, "_loop_client", lambda: client)
        yield calls


@pytest.mark.parametrize(
    ("extra", "kwargs", "message"),
    [
        ({**_EXTRA, "require_included_usage": "true"}, {}, "boolean"),
        ({**_EXTRA, "require_included_usage": 1}, {}, "boolean"),
        ({**_EXTRA, "require_included_usage": None}, {}, "boolean"),
        ({"require_included_usage": True, "auth_scope": "user"}, {}, "named"),
        ({"require_included_usage": True}, {"provider": "openai"}, "only supported for Codex"),
        ({"require_included_usage": False}, {"provider": "openai"}, "only supported for Codex"),
        ({**_EXTRA, "client_params": {"base_url": "https://proxy.example.org"}}, {}, "official"),
        ({**_EXTRA, "codex_home": "/unused"}, {}, "codex_home"),
    ],
)
def test_guard_rejects_ineligible_models(extra: dict[str, object], kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model(extra, **kwargs)


@pytest.mark.parametrize("extra", [{"auth_scope": "user"}, {"codex_home": "/unused"}], ids=["unnamed-user", "shared"])
def test_disabled_guard_allows_unnamed_codex_models(extra: dict[str, object]) -> None:
    model = _model({**extra, "require_included_usage": False}, fallbacks=["api"])
    assert not model.requires_included_usage


def test_aliases_on_one_login_must_agree_and_compaction_cannot_reuse_a_changed_guard() -> None:
    guarded = _model(_EXTRA, context_window=100_000)
    unguarded = _model({**_EXTRA, "require_included_usage": False}, context_window=100_000)
    with pytest.raises(ValueError, match=r"must agree.*require_included_usage"):
        Config(models={"default": guarded, "other": unguarded})
    config = Config(
        models={
            "default": guarded,
            "sol": _model(_EXTRA, context_window=100_000, fallbacks=["api"]),
            "api": ModelConfig(provider="openai", id="api", context_window=100_000),
        },
    )
    history = config.resolve_scope(None).history_settings
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=history,
        active_model_name="default",
    ).execution_plan
    assert plan.text_compaction_available
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=replace(history, compaction_config=CompactionConfig(model="sol")),
        active_model_name="default",
    ).execution_plan
    assert plan.can_summarize_on_active_connection
    assert [(f.model_name, f.use_bound_active_route) for f in plan.compaction_fallbacks] == [
        ("api", False),
        ("default", True),
    ]
    retained = Config(models={"default": unguarded})
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=history,
        active_model_name="default",
        active_config=retained,
    ).execution_plan
    assert not plan.can_summarize_on_active_connection
    assert plan.unavailable_reason == "active_connection_changed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        {"account_id": "acct-other"},
        {"plan_type": "self_serve_business_usage_based"},
        {"plan_type": "unknown"},
        {"rate_limit": {**_ALLOWED, "allowed": 1}},
        {"rate_limit": {**_ALLOWED, "limit_reached": "false"}},
        pytest.param({"rate_limit": {**_ALLOWED, "allowed": False}}, id="contradictory-both-false"),
        pytest.param({"rate_limit": {**_ALLOWED, "limit_reached": True}}, id="contradictory-both-true"),
        {"rate_limit": {"allowed": True, "limit_reached": False}},
        {"rate_limit": {**_ALLOWED, "secondary_window": {}}},
        *(
            pytest.param(
                {"rate_limit": {**_ALLOWED, "secondary_window": {k: v for k, v in _WINDOW.items() if k != key}}},
                id=f"missing-{key}",
            )
            for key in ("reset_after_seconds", "reset_at")
        ),
        *(
            pytest.param(
                {"rate_limit": {**_ALLOWED, "secondary_window": {**_WINDOW, key: value}}},
                id=f"invalid-{key}",
            )
            for key, value in (
                ("reset_after_seconds", True),
                ("reset_at", "2000000000"),
                ("used_percent", -1),
            )
        ),
        *(
            pytest.param(
                {"rate_limit": {**_DENIED, "secondary_window": {**_WINDOW, key: -1}}},
                id=f"denied-with-negative-{key}",
            )
            for key in ("reset_after_seconds", "reset_at")
        ),
        {"spend_control": {"reached": True}},
        {"rate_limit_reached_type": {"type": "rate_limit_reached"}},
        {"rate_limit_upsell": {}},
        {"additional_rate_limits": [{}]},
        *(
            pytest.param({"additional_rate_limits": [limit]}, id=case)
            for case, limit in (
                ("missing-additional-metadata", {"rate_limit": _ALLOWED}),
                ("invalid-limit-name", {**_EXTRA_LIMIT, "limit_name": 1}),
                ("invalid-metered-feature", {**_EXTRA_LIMIT, "metered_feature": None}),
            )
        ),
        httpx.Response(200, content=b"not JSON"),
        httpx.Response(302, headers={"Location": "https://example.org/redirect"}),
        httpx.Response(429, stream=PacedBytes((b"upstream private detail",), drop=True)),
        httpx.Response(501),
        httpx.Response(503, headers={"Retry-After": "60"}, stream=PacedBytes((b"try later",), drop=True)),
        httpx.Response(503, headers={"Retry-After-MS": "60000"}),
        httpx.RemoteProtocolError("malformed response"),
    ],
)
async def test_unverified_check_never_enters_dispatch(
    tmp_path: Path,
    traffic: _Traffic,
    answer: dict[str, object] | httpx.Response | httpx.HTTPError,
) -> None:
    paths = _signed_in_paths(tmp_path)
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    provider = registry.build_model_provider(
        Config(
            models={
                "default": _model(_EXTRA, fallbacks=["backup"]),
                "backup": ModelConfig(provider="synthetic", id="backup"),
            },
        ),
        paths,
        execution_identity=identity,
    )
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD | answer) if isinstance(answer, dict) else answer)
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    on_send = AsyncMock()
    with pytest.raises(ProviderError, match="Could not verify Codex included usage") as error:
        await complete(provider, replace(_REQUEST, on_send=on_send))
    assert type(error.value) is ProviderError
    assert error.value.code == CODEX_INCLUDED_USAGE_BLOCKED
    assert not fails_over(error.value)
    assert not error.value.retryable
    on_send.assert_not_awaited()
    assert len(traffic.checks) == 1
    assert traffic.sends == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "individual_limit",
    [
        None,
        {
            "limit": "100",
            "used": "0",
            "remaining": "100",
            "used_percent": 0,
            "remaining_percent": 100,
            "reset_after_seconds": 60,
            "reset_at": 2000000000,
        },
    ],
)
async def test_spend_control_details_do_not_block_available_allowance(
    tmp_path: Path,
    traffic: _Traffic,
    individual_limit: dict[str, object] | None,
) -> None:
    paths = _signed_in_paths(tmp_path)
    payload = _PAYLOAD | {
        "plan_type": "business",
        "spend_control": {"reached": False, "individual_limit": individual_limit},
    }
    traffic.usage.append(httpx.Response(200, json=payload))

    await complete(_guarded_provider(paths), _REQUEST)

    assert traffic.order == ["usage", "chatgpt.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [403, 503])
async def test_blocked_check_does_not_retry_without_inline_media(
    tmp_path: Path,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    paths = _signed_in_paths(tmp_path)
    refresh = Mock()
    monkeypatch.setattr(httpx, "post", refresh)
    provider = _provider_with_fallbacks(paths)
    traffic.allow_api = True
    attempts = 2 if status == 503 else 1
    traffic.usage.extend(httpx.Response(status, text="upstream private detail") for _ in range(attempts))
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    on_send = AsyncMock()
    image = Image(id="att_photo", content=b"PNG photo", mime_type="image/png")
    message = replace(_REQUEST.messages[0], images=(image,))
    with pytest.raises(ProviderError, match="Could not verify Codex included usage") as error:
        await complete(provider, replace(_REQUEST, messages=(message,), on_send=on_send))
    assert error.value.code == CODEX_INCLUDED_USAGE_BLOCKED
    assert not error.value.retryable
    assert not fails_over(error.value)
    assert len(traffic.checks) == attempts
    on_send.assert_not_awaited()
    assert traffic.sends == []
    refresh.assert_not_called()
    assert "This attempt was not sent" in str(error.value)
    assert "upstream private detail" not in str(error.value)
    if status == 403:
        assert "reconnect your Codex sign-in in Connections" in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [_ALLOWED, _DENIED, None], ids=["allowed", "exhausted", "exhausted-fallback"])
async def test_usage_401_rechecks_refreshed_login_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    limit: dict[str, object] | None,
) -> None:
    paths = _encrypted_paths(tmp_path)
    original = _login(paths, "work")
    fresh = unsigned_jwt({"exp": 4102444800, "sub": "refreshed"})
    refresh = Mock(return_value=httpx.Response(200, json={"access_token": fresh, "account_id": "acct-refreshed"}))
    monkeypatch.setattr(httpx, "post", refresh)
    payload = _PAYLOAD | {"account_id": "acct-refreshed", "rate_limit": limit or _DENIED}
    traffic.usage.extend([httpx.Response(401), httpx.Response(200, json=payload)])
    traffic.allow_api = limit is None
    provider = _provider_with_fallbacks(paths) if limit is None else _guarded_provider(paths)
    on_send = AsyncMock()
    image = Image(id="fixture-photo", content=b"PNG photo", mime_type="image/png")
    message = replace(_REQUEST.messages[0], images=(image,))
    request = replace(_REQUEST, messages=(message,), on_send=on_send)

    if limit == _DENIED:
        with pytest.raises(CodexIncludedUsageExhausted) as error:
            await complete(provider, request)
        assert fails_over(error.value)
        assert not traffic.sends
        on_send.assert_not_awaited()
    else:
        done = await complete(provider, request)
        assert done.message.content == "Answered"
        [sent] = traffic.sends
        assert traffic.order == ["usage", "usage", "openrouter.ai" if limit is None else "chatgpt.com"]
        if limit is None:
            assert done.message.meta.fallback_model == "api"
        else:
            assert sent.headers["authorization"] == f"Bearer {fresh}"
            assert sent.headers["chatgpt-account-id"] == "acct-refreshed"
            assert b"input_image" in sent.content
            assert b"data:image/png;base64,UE5HIHBob3Rv" in sent.content
        on_send.assert_awaited_once()
    refresh.assert_called_once()
    assert [(req.headers["authorization"], req.headers["chatgpt-account-id"]) for req in traffic.checks] == [
        (original, "acct-work"),
        (f"Bearer {fresh}", "acct-refreshed"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh_status", [pytest.param(200, id="usage-rejected-again"), 400, 401, 403, None])
async def test_usage_401_forgets_rejected_login_and_fails_over(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    refresh_status: int | None,
) -> None:
    paths = _encrypted_paths(tmp_path)
    original = _login(paths, "work", refreshable=refresh_status is not None)
    fallback = _login(paths, "work-2")
    fresh = unsigned_jwt({"exp": 4102444800, "sub": "refreshed"})
    payload = {"access_token": fresh} if refresh_status == 200 else {"error": "invalid_grant"}
    refresh = Mock(return_value=httpx.Response(refresh_status, json=payload)) if refresh_status is not None else Mock()
    monkeypatch.setattr(httpx, "post", refresh)
    home = user_codex_home(paths.storage_root, _ALICE, "work")
    traffic.usage.extend(httpx.Response(401) for _ in range(2 if refresh_status == 200 else 1))
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD | {"account_id": "acct-work-2"}))

    provider = _provider_with_fallbacks(paths, second_login=True)
    events = [event async for event in provider.stream(_REQUEST)]

    assert [event.login_required_connection for event in events if isinstance(event, ModelSelected)][-1] == "work"
    [done] = [event for event in events if isinstance(event, TurnCompleted)]
    assert done.message.meta.fallback_model == "work-2"
    [sent] = traffic.sends
    expected = [original, f"Bearer {fresh}", fallback] if refresh_status == 200 else [original, fallback]
    assert [req.headers["authorization"] for req in traffic.checks] == expected
    assert sent.headers["authorization"] == fallback
    assert sent.headers["chatgpt-account-id"] == "acct-work-2"
    assert not (home / "auth.json").exists()
    assert refresh.call_count == int(refresh_status is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh_status", [200, 503], ids=["concurrent-reconnect", "refresh-unavailable"])
async def test_usage_401_preserves_login_on_reconnect_or_outage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    refresh_status: int,
) -> None:
    paths = _signed_in_paths(tmp_path)
    auth_path = user_codex_home(paths.storage_root, _ALICE, "work") / "auth.json"
    saved = auth_path.read_bytes()
    fresh = unsigned_jwt({"exp": 4102444800, "sub": "refreshed"})
    refresh = Mock(return_value=httpx.Response(refresh_status, json={"access_token": fresh}))
    monkeypatch.setattr(httpx, "post", refresh)
    traffic.usage.append(httpx.Response(401))

    async def reconnect() -> httpx.Response:
        nonlocal saved
        assert traffic.checks[-1].headers["authorization"] == f"Bearer {fresh}"
        _login(paths, "work", subject="reconnected")
        saved = auth_path.read_bytes()
        return httpx.Response(401, text="upstream private detail")

    if refresh_status == 200:
        traffic.usage.append(reconnect)
    request = replace(_REQUEST, overrides=RequestOverrides(transient_retries="caller"))
    with pytest.raises(AuthenticationFailed if refresh_status == 200 else ProviderUnavailable) as error:
        await complete(_guarded_provider(paths), request)
    assert error.value.code is None
    if refresh_status == 200:
        assert error.value.status_code == 401
        assert "reconnect" in str(error.value)
        assert "This attempt was not sent." in str(error.value)
        assert "upstream private detail" not in str(error.value)
    assert auth_path.read_bytes() == saved
    assert not traffic.sends
    refresh.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_usage_fetch_presents_401_and_403_as_signed_out(traffic: _Traffic, status: int) -> None:
    traffic.usage.append(httpx.Response(status))
    assert await codex_usage.fetch_codex_usage("fixture-token", "acct-work") == "not_signed_in"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [500, 502, 503, 504, httpx.ReadTimeout, httpx.ReadError, "outer-timeout"])
async def test_transient_usage_failure_rechecks_same_login_before_one_send(
    tmp_path: Path,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    failure: int | type[httpx.HTTPError] | str,
) -> None:
    paths = _encrypted_paths(tmp_path)
    work = _login(paths, "work")
    provider = _guarded_provider(paths)
    if isinstance(failure, str):
        monkeypatch.setattr(codex_usage, "_USAGE_TIMEOUT_SECONDS", 0.05)
        traffic.usage.append(asyncio.Event())
    else:
        response = httpx.Response(failure) if isinstance(failure, int) else failure("connection interrupted")
        traffic.usage.append(response)
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))

    await complete(provider, _REQUEST)

    assert len(traffic.checks) == 2
    assert len(traffic.sends) == 1
    for request in (*traffic.checks, *traffic.sends):
        assert request.headers["authorization"] == work
        assert request.headers["chatgpt-account-id"] == "acct-work"


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["idle", "compaction"])
@pytest.mark.parametrize(
    ("deadline_seconds", "first_stalls", "checks"),
    [(0.6, True, 2), (0.2, False, 2), (0.2, True, 1), (0.6, None, 1)],
    ids=["two-stalled-reads", "fast-503-then-stall", "first-stalled-read", "denied-then-stalled-owner"],
)
async def test_model_deadline_does_not_restart_allowance_check(
    tmp_path: Path,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    deadline_seconds: float,
    first_stalls: bool | None,
    checks: int,
    owner: Literal["idle", "compaction"],
) -> None:
    monkeypatch.setattr(codex_usage, "_USAGE_TIMEOUT_SECONDS", 0.4)
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths, stream_idle_timeout_seconds=deadline_seconds)
    validating = asyncio.Event()
    if first_stalls is None:

        async def stall_owner[T](operation: Callable[..., T], *args: object, **kwargs: object) -> T:
            if operation is codex_login_owner:
                validating.set()
                await asyncio.Future[None]()
            return await asyncio.to_thread(operation, *args, **kwargs)

        threading = SimpleNamespace(to_thread=stall_owner, CancelledError=asyncio.CancelledError)
        monkeypatch.setattr(responses, "asyncio", threading)
        traffic.usage.extend(httpx.Response(200, json=_WEEKLY_DENIAL) for _ in range(2))
    else:
        for _ in range(2):  # Expose an unintended restart instead of falling off the transport script.
            traffic.usage.extend((asyncio.Event() if first_stalls else httpx.Response(503), asyncio.Event()))

    if owner == "idle":
        operation = complete(provider, _REQUEST)
    else:
        # Enough input to shrink and retry if this is mistaken for an ordinary compaction timeout.
        runs = [
            _completed_run("small"),
            _completed_run("large", messages=[Message(role="user", content="word " * 5000)]),
        ]
        operation = summarize_chunk(_summarizer(provider, timeout_seconds=deadline_seconds), None, runs)

    with pytest.raises(ProviderError) as error:
        await operation

    if first_stalls is None:
        assert validating.is_set()
        assert isinstance(error.value, CodexIncludedUsageExhausted)
        assert error.value.retry_after_seconds == 604_800
        recovered = error.value.allowance_recovered
        assert recovered is not None
        assert recovered()  # An unvalidated owner cannot receive a cooldown.
    else:
        assert error.value.code == CODEX_INCLUDED_USAGE_BLOCKED
    assert len(traffic.checks) == checks
    assert traffic.sends == []


@pytest.mark.asyncio
async def test_compaction_deadline_after_grant_is_an_ordinary_timeout(tmp_path: Path, traffic: _Traffic) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths)
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    traffic.replies.append(sse_response([{}], pause_seconds=2))
    with pytest.raises(TimeoutError, match="compaction summary timed out"):
        await generate_compaction_summary(
            model=provider,
            summary_input="input",
            summary_prompt="Summarize",
            timeout_seconds=0.2,
            on_usage=None,
        )
    assert (len(traffic.checks), len(traffic.sends)) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["idle", "compaction"])
async def test_cancellation_during_usage_check_does_not_retry(tmp_path: Path, traffic: _Traffic, owner: str) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths)
    started = asyncio.Event()
    traffic.usage.extend((started, httpx.Response(200, json=_PAYLOAD)))
    operation = (
        complete(provider, _REQUEST)
        if owner == "idle"
        else generate_compaction_summary(
            model=provider,
            summary_input="input",
            summary_prompt="Summarize",
            timeout_seconds=2,
            on_usage=None,
        )
    )
    async with asyncio.TaskGroup() as tasks:
        checking = tasks.create_task(operation)
        await asyncio.wait_for(started.wait(), timeout=2)
        checking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await checking
    assert len(traffic.checks) == 1
    assert traffic.sends == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("additional_reset", "expected_reset"),
    [(2_000_000_000, "2033-05-18T03:33:20Z"), (2_000_000_060, None), (0, None)],
    ids=["same-reset", "conflicting-reset", "unknown-reset"],
)
async def test_selected_connection_checks_every_send_and_recovers(
    tmp_path: Path,
    traffic: _Traffic,
    additional_reset: int,
    expected_reset: str | None,
) -> None:
    paths = _encrypted_paths(tmp_path)
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    personal = _login(paths, "personal")
    config = Config(
        models={"default": _model(_EXTRA), "personal": _model({"auth_scope": "user", "connection": "personal"})},
    )
    guarded = registry.build_model_provider(config, paths, execution_identity=identity)
    with pytest.raises(AuthenticationFailed):
        await complete(guarded, _REQUEST)
    assert traffic.checks == traffic.sends == []

    work = _login(paths, "work")
    extra_limit = {
        **_EXTRA_LIMIT,
        "rate_limit": {**_DENIED, "secondary_window": {**_WINDOW, "used_percent": 0, "reset_at": additional_reset}},
    }
    denied = _PAYLOAD | {"credits": {"has_credits": True, "unlimited": True, "balance": "25.00"}}
    traffic.usage.extend(
        httpx.Response(200, json=payload)
        for payload in (
            denied | {"plan_type": "promax"},
            denied | {"rate_limit": _DENIED, "additional_rate_limits": [extra_limit]},
            denied | {"rate_limit": _DENIED, "rate_limit_reached_type": {"type": "rate_limit_reached"}},
            _PAYLOAD | {"additional_rate_limits": [_EXTRA_LIMIT]},
        )
    )
    traffic.usage.insert(1, httpx.Response(503))
    call = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "weather",
        "arguments": "{}",
        "status": "completed",
    }
    traffic.replies.append(encoded_response(_responses_reply(_item_event("added", call), _completed([call]))))
    first = await complete(guarded, _REQUEST)
    on_send = AsyncMock()
    result = Message(role="tool", tool_call_id="call_1", content="sunny")
    followup = replace(_REQUEST, messages=(*_REQUEST.messages, first.message, result), on_send=on_send)
    with pytest.raises(CodexIncludedUsageExhausted, match="included usage is exhausted") as error:
        await complete(guarded, followup)
    if expected_reset is None:
        assert "Reported reset" not in str(error.value)
    else:
        assert expected_reset in str(error.value)
    pinned = compaction_fork_request(_REQUEST, warm_only=True)
    with pytest.raises(CodexIncludedUsageExhausted, match=r"included usage is exhausted.*2033-05-18T03:33:20Z"):
        await complete(guarded, pinned)
    assert len(traffic.sends) == 1
    on_send.assert_not_awaited()
    unguarded = registry.build_model_provider(config, paths, "personal", execution_identity=identity)
    await complete(unguarded, _REQUEST)
    assert len(traffic.checks) == 4
    await complete(guarded, followup)
    on_send.assert_awaited_once()
    assert [r.headers["authorization"] for r in traffic.sends] == [work, personal, work]
    assert all(
        r.headers["authorization"] == work and r.headers["chatgpt-account-id"] == "acct-work" for r in traffic.checks
    )
    assert [r.headers["chatgpt-account-id"] for r in traffic.sends] == ["acct-work", "acct-personal", "acct-work"]
    assert all("require_included_usage" not in json.loads(r.content) for r in traffic.sends)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 503, "stall"])
async def test_provider_retries_need_fresh_permission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    status: int | Literal["stall"],
) -> None:
    paths = _encrypted_paths(tmp_path)
    old = _login(paths, "work")
    fresh = unsigned_jwt({"exp": 4102444800, "sub": "refreshed"})
    refresh = Mock(return_value=httpx.Response(200, json={"access_token": fresh, "account_id": "acct-refreshed"}))
    monkeypatch.setattr(httpx, "post", refresh)
    provider = _guarded_provider(paths, stream_idle_timeout_seconds=60 if status == "stall" else None)
    if status == "stall":
        deadline: asyncio.Timeout | None = None

        def record_timeout(seconds: float) -> asyncio.Timeout:
            nonlocal deadline
            deadline = asyncio.timeout(seconds)
            return deadline

        class _StalledBody(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                assert deadline is not None
                # Expire only the body read so preflight can finish on both attempts.
                deadline.reschedule(asyncio.get_running_loop().time())
                yield await asyncio.Future[bytes]()

        monkeypatch.setattr(stream_guard, "asyncio", SimpleNamespace(timeout=record_timeout))
        error = httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_StalledBody())
    else:
        error = httpx.Response(status, headers={"Retry-After": "0.001"}, json={"error": {"message": "Retry"}})
    traffic.replies.append(error)
    expected_account = "acct-refreshed" if status == 401 else "acct-work"
    traffic.usage.extend(
        [
            httpx.Response(200, json=_PAYLOAD),
            httpx.Response(200, json=_PAYLOAD | {"account_id": expected_account, "rate_limit": _DENIED}),
        ],
    )
    with pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(provider, _REQUEST)
    assert [r.headers["authorization"] for r in traffic.sends] == [old]
    assert [r.headers["authorization"] for r in traffic.checks] == [old, f"Bearer {fresh}" if status == 401 else old]
    assert traffic.checks[1].headers["chatgpt-account-id"] == expected_account


async def _verify(
    *,
    scope: str | None = "work",
    bearer: str = "fixture-token",
    account: str = "acct-work",
    deadline: AttemptDeadlineError | None = None,
    provider: str = "Codex",
    force_fresh: bool = False,
) -> int:
    return await codex_usage.require_included_usage(
        bearer,
        account,
        provider=provider,
        deadline_error=deadline,
        scope_key=scope,
        force_fresh=force_fresh,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("manual_before_retry", [True, False])
async def test_transient_guard_retry_orders_denial_from_its_own_get(
    traffic: _Traffic,
    manual_before_retry: bool,
) -> None:
    started, release = traffic.hold_usage(None, status=503)
    retried, finish = traffic.hold_usage(_WEEKLY_DENIAL)
    guard = asyncio.create_task(_verify())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if manual_before_retry:
            manual = codex_usage.begin_allowance_check("work", "acct-work")
        release.set()
        await asyncio.wait_for(retried.wait(), timeout=5)
        if not manual_before_retry:
            manual = codex_usage.begin_allowance_check("work", "acct-work")
        approve = manual.verified_publication(_SAFE_PAYLOAD, "acct-work")
        assert approve is not None
        approve()
    finally:
        release.set()
        finish.set()
        with pytest.raises(CodexIncludedUsageExhausted) as denied:
            await guard
    recovered = denied.value.allowance_recovered
    assert recovered is not None
    assert recovered() != manual_before_retry
    assert len(traffic.checks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("close_after_turn", [False, True])
async def test_clean_codex_stream_reuses_allowance_and_updates_display(
    tmp_path: Path,
    traffic: _Traffic,
    close_after_turn: bool,
) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths)
    traffic.usage.append(httpx.Response(200, json=_SAFE_PAYLOAD))
    traffic.replies.append(_reply(_HEADERS))

    if close_after_turn:
        stream = provider.stream(_REQUEST)
        async with closing_async_stream(stream):
            async for event in stream:
                if isinstance(event, TurnCompleted):
                    break
            else:
                pytest.fail("Codex did not complete the turn")
    else:
        await complete(provider, _REQUEST)
    await complete(provider, _REQUEST)

    assert (len(traffic.checks), len(traffic.sends)) == (1, 2)
    home = user_codex_home(paths.storage_root, _ALICE, "work")
    owner = codex_login_owner(codex_home=home, credentials_manager=get_runtime_credentials_manager(paths))
    scope = limit_store.normalize_codex_scope_key(home, owner)
    reading = limit_store.get_passive_windows("codex", scope)
    assert reading is not None
    assert reading.plan == "ChatGPT Pro"
    assert [(w.id, w.used_percent) for w in reading.windows] == [("seven_day", 17)]


@pytest.mark.asyncio
async def test_completed_refusal_invalidates_allowance_grant(tmp_path: Path, traffic: _Traffic) -> None:
    provider = _guarded_provider(_signed_in_paths(tmp_path))
    item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "I can't help."}],
    }
    traffic.replies.append(encoded_response(_responses_reply(_completed([item]))))
    denied = _PAYLOAD | {"rate_limit": _DENIED}
    traffic.usage.extend(httpx.Response(200, json=payload) for payload in (_SAFE_PAYLOAD, denied))

    with pytest.raises(ModelSafeguardRefusal) as raised:
        await complete(provider, _REQUEST)
    assert raised.value.provider_code == "refusal"

    on_send = AsyncMock()
    with pytest.raises(CodexIncludedUsageExhausted):
        await complete(provider, replace(_REQUEST, on_send=on_send))
    assert (len(traffic.checks), len(traffic.sends)) == (2, 1)
    on_send.assert_not_awaited()


@pytest.mark.asyncio
async def test_caller_managed_retry_rechecks_usage_after_completion(tmp_path: Path, traffic: _Traffic) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths)
    denied = _PAYLOAD | {"rate_limit": _DENIED}
    traffic.usage.extend(httpx.Response(200, json=payload) for payload in (_SAFE_PAYLOAD, denied))
    request = replace(_REQUEST, overrides=replace(_REQUEST.overrides, transient_retries="caller"))
    await complete(provider, request)
    with pytest.raises(CodexIncludedUsageExhausted):
        await complete(provider, request)
    assert (len(traffic.checks), len(traffic.sends)) == (2, 1)


@pytest.mark.asyncio
async def test_turning_guard_back_on_rechecks_after_an_unguarded_send(tmp_path: Path, traffic: _Traffic) -> None:
    paths = _signed_in_paths(tmp_path)
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD) for _ in range(2))
    await complete(_guarded_provider(paths), _REQUEST)
    traffic.replies.append(_reply(_HEADERS | {"x-codex-primary-used-percent": "95"}))
    await complete(_usage_provider(paths, _EXTRA | {"require_included_usage": False}), _REQUEST)
    assert len(traffic.checks) == 1
    await complete(_guarded_provider(paths), _REQUEST)
    assert (len(traffic.checks), len(traffic.sends)) == (2, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["truncated", "retry"])
async def test_unclean_attempt_drops_a_warm_grant(tmp_path: Path, traffic: _Traffic, failure: str) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths)
    denial = httpx.Response(200, json=_PAYLOAD | {"rate_limit": _DENIED})
    traffic.usage.extend((httpx.Response(200, json=_SAFE_PAYLOAD), denial))
    await complete(provider, _REQUEST)
    if failure == "truncated":
        traffic.replies.append(encoded_response(_responses_reply(*_text_events("Partial"))))
        with pytest.raises(ProviderError):
            await complete(provider, _REQUEST)
        assert len(traffic.checks) == 1
    else:
        retry = httpx.Response(503, headers={"Retry-After": "0.001"}, json={"error": {"message": "Retry"}})
        traffic.replies.append(retry)
    with pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(provider, _REQUEST)
    assert (len(traffic.checks), len(traffic.sends)) == (2, 2)


@pytest.mark.parametrize(("home", "owner"), [(None, "owner"), (" ", "owner"), ("/codex", None), ("/codex", " ")])
def test_cache_scope_requires_both_home_and_owner(home: str | None, owner: str | None) -> None:
    assert codex_usage.codex_allowance_scope_key(home, owner) is None


@pytest.mark.asyncio
async def test_grants_are_bound_to_token_account_and_scope(traffic: _Traffic) -> None:
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD | {"account_id": None}) for _ in range(6))
    first = await _verify()
    deadline = AttemptDeadlineError(ProviderError("unchanged", provider="Codex"))
    old_error = deadline.error
    assert await _verify(deadline=deadline) == first
    assert deadline.error is old_error
    rotated = await _verify(bearer="rotated")
    assert rotated != first
    assert await _verify(bearer="rotated", account="different-account") != rotated
    await _verify(scope="other")
    await _verify(scope=None)
    await _verify(scope=None)
    assert len(traffic.checks) == 6


@pytest.mark.asyncio
async def test_allowance_lru_evicts_the_oldest_scope(traffic: _Traffic, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(codex_usage, "_MAX_ALLOWANCE_CACHE_ENTRIES", 2)
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD) for _ in range(4))
    first = await _verify()
    second = await _verify(scope="other")
    assert await _verify() == first
    await _verify(scope="third")
    assert await _verify() == first
    assert await _verify(scope="other") > second
    assert len(traffic.checks) == 4


@pytest.mark.asyncio
async def test_suspend_expires_grant_even_if_monotonic_clock_barely_moves(
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wall, mono = _fake_clock(monkeypatch, _WINDOW["reset_at"] - 3600)
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD) for _ in range(2))
    generation = await _verify()
    wall[0] += 899
    mono[0] += 0.5
    assert await _verify() == generation
    wall[0] += 2
    assert await _verify() > generation
    assert len(traffic.checks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ttl", "earlier-reset", "later-reset"])
async def test_passive_updates_can_only_shorten_grant_lifetime(
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    reset = _WINDOW["reset_at"]
    wall, mono = _fake_clock(monkeypatch, reset - 600)
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD) for _ in range(2))
    generation = await _verify()
    mono[0] += 899
    wall[0] += 60
    drift = 30 if mode == "later-reset" else -30
    codex_usage.observe_codex_response_headers(
        "work",
        _HEADERS | {"x-codex-primary-reset-at": "", "x-codex-primary-reset-after-seconds": str(540 + drift)},
        generation=generation,
    )
    if mode != "ttl":
        wall[0] = reset + min(0, drift) - 1
    assert await _verify() == generation
    if mode == "ttl":
        mono[0] += 1
    else:
        wall[0] += 1
    assert await _verify() > generation
    assert len(traffic.checks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "window"),
    [
        ({}, _SAFE_WINDOW | {"used_percent": 90}),
        ({}, _SAFE_WINDOW | {"reset_after_seconds": 0}),
        ({}, _SAFE_WINDOW | {"reset_at": 1}),
        ({"additional_rate_limits": [_EXTRA_LIMIT]}, _SAFE_WINDOW),
    ],
)
async def test_allowed_but_unsafe_to_cache_is_probed_each_time(
    traffic: _Traffic,
    extra: dict[str, object],
    window: dict[str, int],
) -> None:
    payload = _SAFE_PAYLOAD | extra | {"rate_limit": _SAFE_LIMIT | {"primary_window": window}}
    traffic.usage.extend(httpx.Response(200, json=payload) for _ in range(2))
    await _verify()
    await _verify()
    assert len(traffic.checks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {"x-codex-rate-limit-reached-type": "primary"},
        {"x-codex-active-limit": "codex_other"},
        {"x-codex-active-limit": "Unknown"},
        {"x-codex-limit-name": "codex_other"},
        {"X-Codex-Plan-Type": "plus"},
        {"x-codex-spark-primary-used-percent": "1"},
        {"x-other-secondary-used-percent": "1"},
        {"x-other-limit-name": "Another limit"},
        {"x-codex-secondary-window-minutes": "0", "x-codex-secondary-used-percent": "1"},
        {"x-codex-secondary-window-minutes": "bad", "x-codex-secondary-used-percent": "NaN"},
        {"x-codex-primary-used-percent": "-1"},
        {"x-codex-primary-used-percent": "90"},
        {"x-codex-primary-used-percent": "inf"},
        {"x-codex-primary-window-minutes": "10080.5"},
        {"x-codex-primary-window-minutes": "300"},
        {"x-codex-primary-window-minutes": None},
        {"x-codex-primary-reset-at": "1"},
        {"x-codex-primary-reset-at": "-1", "x-codex-primary-reset-after-seconds": "60"},
        {"x-codex-primary-reset-after-seconds": "-1"},
        {"x-codex-primary-reset-at": str(_WINDOW["reset_at"] + 61)},
        {"x-codex-primary-used-percent": None, "x-codex-primary-window-minutes": "0"},
    ],
)
async def test_contradictory_passive_headers_force_next_probe(traffic: _Traffic, headers: dict[str, object]) -> None:
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD) for _ in range(2))
    generation = await _verify()
    codex_usage.observe_codex_response_headers("work", _HEADERS | headers, generation=generation)
    assert await _verify() > generation
    # A late response from the invalidated generation must not affect the new grant.
    codex_usage.observe_codex_response_headers("work", _HEADERS | headers, generation=generation)
    await _verify()
    assert len(traffic.checks) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["primary-denied", "additional-denied", "unverified"])
async def test_high_passive_usage_needs_fresh_primary_exhaustion(
    tmp_path: Path,
    traffic: _Traffic,
    decision: str,
) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _guarded_provider(paths)
    traffic.replies.append(_reply(_HEADERS | {"x-codex-primary-used-percent": "100"}))
    payload = {
        "primary-denied": {
            "rate_limit": _DENIED,
            "rate_limit_reached_type": {"type": "rate_limit_reached", "details": "default"},
        },
        "additional-denied": {"additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": _DENIED}]},
        "unverified": {"rate_limit": _DENIED, "spend_control": {"reached": True}},
    }[decision]
    traffic.usage.extend(httpx.Response(200, json=_SAFE_PAYLOAD | data) for data in ({}, payload))

    await complete(provider, _REQUEST)
    with pytest.raises(ProviderError) as error:
        await complete(provider, _REQUEST)
    exhausted = decision == "primary-denied"
    assert error.value.code == (CODEX_INCLUDED_USAGE_EXHAUSTED if exhausted else CODEX_INCLUDED_USAGE_BLOCKED)
    assert isinstance(error.value, CodexIncludedUsageExhausted) == exhausted
    assert fails_over(error.value) == exhausted
    assert not error.value.retryable
    assert error.value.retry_after_seconds == (60.0 if exhausted else None)
    assert (len(traffic.checks), len(traffic.sends)) == (2, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("active", ["premium", " CoDeX ", ""])
async def test_ordinary_limit_names_keep_grant(traffic: _Traffic, active: str) -> None:
    traffic.usage.append(httpx.Response(200, json=_SAFE_PAYLOAD))
    generation = await _verify()
    headers = _HEADERS | {"x-codex-active-limit": active, "X-Codex-Limit-Name": active}
    codex_usage.observe_codex_response_headers("work", headers, generation=generation)
    assert await _verify() == generation
    assert len(traffic.checks) == 1


@pytest.mark.asyncio
async def test_probe_publishes_allow_and_deny_but_never_uses_display_as_permission(traffic: _Traffic) -> None:
    limit_store.record_codex_headers("work", _HEADERS)
    codex_usage.observe_codex_response_headers("work", _HEADERS, generation=0)
    denied = _SAFE_PAYLOAD | {"rate_limit": _DENIED}
    traffic.usage.extend(
        [
            httpx.Response(200, json=denied),
            httpx.Response(200, json=denied | {"account_id": "foreign"}),
            httpx.Response(429),
            httpx.Response(200, json=_SAFE_PAYLOAD),
        ],
    )
    with pytest.raises(ProviderError, match="exhausted"):
        await _verify()
    reading = limit_store.get_passive_windows("codex", "work")
    assert reading is not None
    assert reading.windows[0].used_percent == 0
    for _ in range(2):
        with pytest.raises(ProviderError, match="Could not verify"):
            await _verify()
        assert limit_store.get_passive_windows("codex", "work") == reading
    await _verify()
    reading = limit_store.get_passive_windows("codex", "work")
    assert reading is not None
    assert reading.windows[0].used_percent == 12
    assert len(traffic.checks) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_signed_out_allowance_probe_demotes_prior_reading(traffic: _Traffic, status: int) -> None:
    traffic.usage.extend([httpx.Response(200, json=_SAFE_PAYLOAD), httpx.Response(status)])
    await _verify()
    reading = limit_store.get_passive_windows("codex", "work")
    assert reading is not None

    deadline = AttemptDeadlineError()
    error_type = codex_usage.CodexUsageUnauthorized if status == 401 else ProviderError
    with pytest.raises(error_type, match="reconnect"):
        await _verify(force_fresh=True, deadline=deadline)
    assert deadline.error is None
    assert limit_store.get_passive_windows("codex", "work") == replace(reading, fresh_eligible=False)
    traffic.usage.append(httpx.Response(200, json=_SAFE_PAYLOAD))
    await _verify()
    assert len(traffic.checks) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["primary-denied", "additional-denied", "cancel-one", "cancel-all"])
async def test_shared_probe_waiter_deadlines_and_cancellation(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    started, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def read(*_args: object, **_kwargs: object) -> dict[str, object]:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return {
            "primary-denied": _PAYLOAD | {"rate_limit": _DENIED},
            "additional-denied": _SAFE_PAYLOAD | {"additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": _DENIED}]},
        }.get(mode, _SAFE_PAYLOAD)

    probe = AsyncMock(side_effect=read)
    monkeypatch.setattr(codex_usage, "_read_usage", probe)
    first, second = AttemptDeadlineError(), AttemptDeadlineError()
    one = asyncio.create_task(_verify(deadline=first, provider="First"))
    await started.wait()
    two = asyncio.create_task(_verify(deadline=second, provider="Second"))
    await asyncio.sleep(0)  # Let the second caller join the blocked read.
    assert first.error is not None
    assert second.error is not None
    assert first.error is not second.error
    if mode.endswith("-denied"):
        release.set()
        with pytest.raises(ProviderError, match="exhausted") as one_error:
            await one
        with pytest.raises(ProviderError, match="exhausted") as two_error:
            await two
        assert one_error.value is not two_error.value
        assert all(
            isinstance(error, CodexIncludedUsageExhausted) == (mode == "primary-denied")
            for error in (one_error.value, two_error.value)
        )
        assert (one_error.value.provider, two_error.value.provider) == ("First", "Second")
        assert first.error is second.error is None
    else:
        one.cancel()
        with pytest.raises(asyncio.CancelledError):
            await one
        assert first.error is not None
        assert first.error.code == CODEX_INCLUDED_USAGE_BLOCKED
        assert not cancelled.is_set()
        if mode == "cancel-all":
            two.cancel()
            with pytest.raises(asyncio.CancelledError):
                await two
            await cancelled.wait()
            assert second.error is not None
        else:
            release.set()
            assert await two == await _verify()
            assert second.error is None
    probe.assert_awaited_once()
    if mode == "cancel-all":
        release.set()
        await _verify()
        assert probe.await_count == 2


@pytest.mark.asyncio
async def test_force_fresh_retires_a_pending_probe_and_bypasses_the_new_grant(monkeypatch: pytest.MonkeyPatch) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def read(*_args: object, **_kwargs: object) -> dict[str, object]:
        if not started.is_set():
            started.set()
            await release.wait()
            return _SAFE_PAYLOAD | {"plan_type": "plus"}
        return _SAFE_PAYLOAD

    probe = AsyncMock(side_effect=read)
    monkeypatch.setattr(codex_usage, "_read_usage", probe)
    old = asyncio.create_task(_verify())
    try:
        await started.wait()
        fresh = await _verify(force_fresh=True)
    finally:
        release.set()
        previous = await old
    assert fresh > previous
    assert await _verify() == fresh
    reading = limit_store.get_passive_windows("codex", "work")
    assert reading is not None
    assert reading.plan == "ChatGPT Pro"
    assert await _verify(force_fresh=True) > fresh
    assert probe.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["allowed", "exhausted", "disconnected"])
async def test_guarded_chain_checks_each_login_before_considering_the_api_fallback(
    tmp_path: Path,
    traffic: _Traffic,
    second: str,
) -> None:
    paths = _signed_in_paths(tmp_path)
    traffic.allow_api = True
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD | {"rate_limit": _DENIED}))
    if second != "disconnected":
        _login(paths, "work-2")
        traffic.usage.append(
            httpx.Response(
                200,
                json=_PAYLOAD
                | {
                    "account_id": "acct-work-2",
                    "rate_limit": _ALLOWED if second == "allowed" else _DENIED,
                },
            ),
        )

    provider = _provider_with_fallbacks(paths, second_login=True)
    events = [event async for event in provider.stream(_REQUEST)]

    [done] = [event for event in events if isinstance(event, TurnCompleted)]
    assert done.message.meta.fallback_model == ("work-2" if second == "allowed" else "api")
    assert done.message.content == "Answered"
    assert [req.headers["ChatGPT-Account-Id"] for req in traffic.checks] == (
        ["acct-work"] if second == "disconnected" else ["acct-work", "acct-work-2"]
    )
    [sent] = traffic.sends
    if second == "allowed":
        assert sent.url.host == "chatgpt.com"
        assert sent.headers["ChatGPT-Account-Id"] == "acct-work-2"
        assert sent.headers["Authorization"] == traffic.checks[-1].headers["Authorization"]
    else:
        assert sent.url.host == "openrouter.ai"
        assert "ChatGPT-Account-Id" not in sent.headers
    selected = [event for event in events if isinstance(event, ModelSelected)]
    assert selected[-1].login_required_connection == ("work-2" if second == "disconnected" else None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("windows", "delay"),
    [
        pytest.param(((100, 90, 1000), (100, 0, 27)), 27, id="earliest-exhausted-window"),
        pytest.param(((100, 85, 8), (99, 5, 5)), 85, id="ignore-window-with-remaining-usage"),
        pytest.param(((95, 24, 1000), (90, 32, 1000)), 24, id="no-individually-exhausted-window"),
        pytest.param(((100, 0, -2), (100, 0, 0)), 120, id="missing-reset-hint"),
        pytest.param(((100, 604_800, 604_800), (100, 0, 0)), 604_800, id="weekly-reset"),
    ],
)
async def test_verified_exhaustion_skips_probes_until_the_primary_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    windows: tuple[tuple[int, int, int], ...],
    delay: int,
) -> None:
    wall, mono = _fake_clock(monkeypatch, 1_900_000_000)
    primary, secondary = (
        {**_WINDOW, "used_percent": used, "reset_after_seconds": relative, "reset_at": int(wall[0]) + offset}
        for used, relative, offset in windows
    )
    provider = _provider_with_fallbacks(_signed_in_paths(tmp_path))
    traffic.allow_api = True
    traffic.usage.extend(
        [
            httpx.Response(
                200,
                json=_PAYLOAD
                | {
                    "rate_limit": _DENIED | {"primary_window": primary, "secondary_window": secondary},
                    # A separate limit resetting earlier is not evidence the primary subscription will recover.
                    "additional_rate_limits": [
                        _EXTRA_LIMIT
                        | {
                            "rate_limit": _DENIED
                            | {
                                "secondary_window": _WINDOW | {"reset_after_seconds": 1},
                            },
                        },
                    ],
                },
            ),
            httpx.Response(200, json=_PAYLOAD),
        ],
    )

    assert (await complete(provider, _REQUEST)).message.meta.fallback_model == "api"
    mono[0] += delay - 1
    wall[0] += delay - 1
    assert (await complete(provider, _REQUEST)).message.meta.fallback_model == "api"
    assert traffic.order == ["usage", "openrouter.ai", "openrouter.ai"]
    mono[0] += 1
    wall[0] += 1
    assert (await complete(provider, _REQUEST)).message.meta.fallback_model is None
    assert traffic.order[-2:] == ["usage", "chatgpt.com"]


@pytest_asyncio.fixture
async def cooling(tmp_path: Path, traffic: _Traffic) -> tuple[RuntimePaths, ModelProvider]:
    paths = _signed_in_paths(tmp_path)
    primary = _provider_with_fallbacks(paths)
    traffic.allow_api = True
    traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model == "api"
    return paths, primary


@pytest_asyncio.fixture
async def reader() -> AsyncIterator[CodexUsageReader]:
    reader = CodexUsageReader()
    yield reader
    await reader.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source",
    ["manual", "foreign", "display-only", "exhausted", "spend", "passive", "deduped", "other-home"],
)
async def test_only_strict_live_approval_can_restore_priority(
    cooling: tuple[RuntimePaths, ModelProvider],
    traffic: _Traffic,
    reader: CodexUsageReader,
    source: str,
) -> None:
    paths, primary = cooling
    config = Config(models={"default": _model(_EXTRA)})
    check = partial(reader.probe_quota, config, paths, _ALICE, "work", can_probe=lambda: True)
    payload = {
        "foreign": _SAFE_PAYLOAD | {"account_id": "foreign"},
        "display-only": {"plan_type": "pro"},
        "exhausted": _WEEKLY_DENIAL,
        "spend": _SAFE_PAYLOAD | {"spend_control": {"reached": True}},
    }.get(source, _SAFE_PAYLOAD)
    traffic.usage.append(httpx.Response(200, json=payload))
    if source == "other-home":
        _login(paths, "work-2", account_id="acct-work")
        await complete(_usage_provider(paths, _EXTRA | {"connection": "work-2"}), _REQUEST)
    else:
        limit_store._clear()  # Make even an incidental display check due.
        await check(force=source not in {"passive", "deduped"})
        if source == "deduped":
            await check(force=True)
    assert len(traffic.checks) == 2
    traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model == "api"
    assert len(traffic.checks) == (3 if source == "manual" else 2)  # Recovery did not grant a send.


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["eligible", "ineligible", "newer-guard"])
async def test_manual_refresh_joins_after_wham_before_owner_validation(
    cooling: tuple[RuntimePaths, ModelProvider],
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    reader: CodexUsageReader,
    case: str,
) -> None:
    paths, primary = cooling
    config = Config(models={"default": _model(_EXTRA)})
    check = partial(reader.probe_quota, config, paths, _ALICE, "work", can_probe=lambda: True)
    limit_store._clear()
    publishing, joined, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    read_scope = reader._read_quota_storage
    eligible = True

    async def delay_validation[T](operation: Callable[..., T], *args: object) -> T:
        if not args:  # The final owner check and publication run together in a bound worker call.
            publishing.set()
            await finish.wait()
        return await run_blocking_until_complete(operation, *args)

    async def mark_join[T](operation: Callable[[], T]) -> T:
        result = await read_scope(operation)
        joined.set()  # The waiter acquires the flight before yielding again.
        return result

    monkeypatch.setattr(codex_quota, "run_blocking_until_complete", delay_validation)
    traffic.usage.append(httpx.Response(200, json=_SAFE_PAYLOAD))
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(check(force=False))
        try:
            await asyncio.wait_for(publishing.wait(), timeout=5)
            monkeypatch.setattr(reader, "_read_quota_storage", mark_join)
            tasks.create_task(check(force=True, can_probe=lambda: eligible))
            await asyncio.wait_for(joined.wait(), timeout=5)
            eligible = case != "ineligible"
            if case == "newer-guard":
                traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
                with pytest.raises(CodexIncludedUsageExhausted):
                    await complete(_guarded_provider(paths, id="gpt-6.3-astra"), _REQUEST)
        finally:
            finish.set()
    assert len(traffic.checks) == (3 if case == "newer-guard" else 2)
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model == (None if case == "eligible" else "api")


@pytest.mark.asyncio
@pytest.mark.parametrize("cooldown", [0, 30, 120], ids=["only-allowance", "quota", "outage"])
async def test_sibling_recovery_outlives_a_grant_but_keeps_ordinary_cooldowns(
    cooling: tuple[RuntimePaths, ModelProvider],
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
    cooldown: int,
) -> None:
    _, mono = _fake_clock(monkeypatch, 1_900_000_000)
    paths, primary = cooling
    (key,) = fallback_stage._EXHAUSTION_UNTIL
    started, release = traffic.hold_usage(_SAFE_PAYLOAD)
    sibling = asyncio.create_task(complete(_guarded_provider(paths, id="gpt-6.3-astra"), _REQUEST))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await complete(_usage_provider(paths, _EXTRA | {"require_included_usage": False}), _REQUEST)
        if cooldown:
            error = (
                ProviderUnavailable("outage", provider="Codex")
                if cooldown == 120
                else ProviderError("quota", provider="Codex", code=QUOTA_EXHAUSTED, retry_after_seconds=30)
            )
            fallback_stage._remember_reset(key, error)
    finally:
        release.set()
        await sibling
    if cooldown:
        mono[0] += cooldown - 1
        assert (await complete(primary, _REQUEST)).message.meta.fallback_model == "api"
        mono[0] += 1
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model is None
    assert traffic.order[-2:] == ["usage", "chatgpt.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", [False, True], ids=["same-login", "replacement-login"])
async def test_only_the_same_login_inherits_an_active_exhaustion_reset(
    tmp_path: Path,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    replacement: bool,
) -> None:
    _, mono = _fake_clock(monkeypatch, 1_900_000_000)
    paths = _signed_in_paths(tmp_path)
    primary = _provider_with_fallbacks(paths)
    traffic.allow_api = True
    traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model == "api"
    (key,) = fallback_stage._EXHAUSTION_UNTIL
    if replacement:
        _login(paths, "work")  # The replacement is published before the old login's cooldown is retired.
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD | {"rate_limit": _DENIED}))
    with pytest.raises(CodexIncludedUsageExhausted) as denied:
        await complete(_guarded_provider(paths), _REQUEST)
    fallback_stage._remember_reset(key, denied.value)
    mono[0] += 60
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model == (None if replacement else "api")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later",
    ["denial", "sibling-denial", "sibling-403", "manual-denial", "automatic-denial", "approval", "reconnect"],
)
async def test_late_guard_results_do_not_override_newer_priority(
    tmp_path: Path,
    traffic: _Traffic,
    reader: CodexUsageReader,
    later: str,
) -> None:
    paths = _signed_in_paths(tmp_path)
    primary = _provider_with_fallbacks(paths)
    traffic.allow_api = True
    newer_denial = later in {"denial", "sibling-denial", "manual-denial"}
    display = later in {"manual-denial", "automatic-denial"}
    last_resort = display or later in {"sibling-denial", "sibling-403"}
    earlier_approval = newer_denial or last_resort
    if last_resort:
        traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
        assert (await complete(primary, _REQUEST)).message.meta.fallback_model == "api"
        traffic.replies.append(httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "quota"}}))
    started, release = traffic.hold_usage(_PAYLOAD if earlier_approval else _WEEKLY_DENIAL)
    request = replace(_REQUEST, force_fresh_allowance=True)
    old = asyncio.create_task(complete(primary, request))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if later == "reconnect":
            assert await CODEX_LOGINS.disconnect(paths, _ALICE, "work")
            _login(paths, "work")
        elif later == "denial":
            traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
            assert (await complete(primary, request)).message.meta.fallback_model == "api"
        elif display:
            limit_store._clear()  # Make the automatic display check due as well.
            cooldowns = fallback_stage._EXHAUSTION_UNTIL.copy()
            traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL))
            await reader.probe_quota(
                Config(models={"default": _model(_EXTRA)}),
                paths,
                _ALICE,
                "work",
                can_probe=lambda: True,
                force=later == "manual-denial",
            )
            assert len(traffic.checks) == 3
            assert cooldowns == fallback_stage._EXHAUSTION_UNTIL
        elif last_resort:
            denied = later == "sibling-denial"
            traffic.usage.append(httpx.Response(200, json=_WEEKLY_DENIAL) if denied else httpx.Response(403))
            with pytest.raises(ProviderError) as error:
                await complete(_guarded_provider(paths, id="gpt-6.3-astra"), request)
            assert error.value.code == (CODEX_INCLUDED_USAGE_EXHAUSTED if denied else CODEX_INCLUDED_USAGE_BLOCKED)
        else:
            traffic.usage.append(httpx.Response(200, json=_SAFE_PAYLOAD))
            await complete(_guarded_provider(paths, id="gpt-6.3-astra"), request)
            await complete(_usage_provider(paths, _EXTRA | {"require_included_usage": False}), _REQUEST)
    finally:
        release.set()
        assert (await old).message.meta.fallback_model == (None if earlier_approval else "api")
    if last_resort:
        # Discard the independent API cooldown before checking the Codex route's priority.
        fallback_stage._COOLDOWN_UNTIL.clear()
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    assert (await complete(primary, _REQUEST)).message.meta.fallback_model == ("api" if newer_denial else None)


@pytest.mark.asyncio
async def test_disabling_the_guard_does_not_inherit_its_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    traffic: _Traffic,
) -> None:
    _fake_clock(monkeypatch, 1_900_000_000)
    paths = _signed_in_paths(tmp_path)
    traffic.allow_api = True
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD | {"rate_limit": _DENIED}))

    assert (await complete(_provider_with_fallbacks(paths), _REQUEST)).message.meta.fallback_model == "api"
    assert (await complete(_provider_with_fallbacks(paths), _REQUEST)).message.meta.fallback_model == "api"

    reloaded = _provider_with_fallbacks(paths, guarded=False)
    assert (await complete(reloaded, _REQUEST)).message.meta.fallback_model is None
    assert traffic.order == ["usage", "openrouter.ai", "openrouter.ai", "chatgpt.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery", ["reconnect", "last-resort"])
async def test_guard_can_probe_again_before_reset(
    tmp_path: Path,
    traffic: _Traffic,
    recovery: str,
) -> None:
    paths = _signed_in_paths(tmp_path)
    provider = _provider_with_fallbacks(paths)
    traffic.allow_api = True
    traffic.usage.extend(
        httpx.Response(200, json=_PAYLOAD | {"rate_limit": decision}) for decision in (_DENIED, _ALLOWED)
    )
    assert (await complete(provider, _REQUEST)).message.meta.fallback_model == "api"
    if recovery == "reconnect":
        assert await CODEX_LOGINS.disconnect(paths, _ALICE, "work")
        _login(paths, "work")
    else:
        traffic.replies.append(httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "quota"}}))

    assert (await complete(provider, _REQUEST)).message.meta.fallback_model is None
    assert traffic.order == [
        "usage",
        "openrouter.ai",
        *(["openrouter.ai"] if recovery == "last-resort" else []),
        "usage",
        "chatgpt.com",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_denied", [True, False], ids=["verified-exhaustion", "additional-only"])
async def test_compaction_fallback_requires_a_reroutable_allowance_denial(
    tmp_path: Path,
    traffic: _Traffic,
    *,
    primary_denied: bool,
) -> None:
    paths = _signed_in_paths(tmp_path)
    primary = _guarded_provider(paths)
    api = registry.build_single_model_provider(Config(models={"default": _API_MODEL}), paths, purpose="summary")
    summary = _summarizer(primary, fallback=SummaryModel(api, "api", 16_000))
    traffic.allow_api = True
    traffic.usage.append(
        httpx.Response(
            200,
            json=_PAYLOAD
            | {
                "rate_limit": _DENIED if primary_denied else _ALLOWED,
                "additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": _DENIED}],
            },
        ),
    )
    runs = [_completed_run("saved-turn")]

    if primary_denied:
        assert (await summarize_chunk(summary, None, runs)).summary == "Answered"
        assert traffic.order == ["usage", "openrouter.ai"]
    else:
        with pytest.raises(ProviderError, match="included usage is exhausted") as error:
            await summarize_chunk(summary, None, runs)
        assert error.value.code == CODEX_INCLUDED_USAGE_BLOCKED
        assert traffic.order == ["usage"]


@pytest.mark.asyncio
async def test_tool_followup_fails_over_without_replaying_codex_state(tmp_path: Path, traffic: _Traffic) -> None:
    provider = _provider_with_fallbacks(_signed_in_paths(tmp_path))
    traffic.allow_api = True
    traffic.usage.extend(
        httpx.Response(200, json=_PAYLOAD | {"rate_limit": decision}) for decision in (_ALLOWED, _DENIED)
    )
    reasoning = {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "codex-only"}
    call = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "echo",
        "arguments": '{"text": "sunny"}',
        "status": "completed",
    }
    traffic.replies.append(
        encoded_response(_responses_reply(_item_event("added", call), _completed([reasoning, call]))),
    )
    messages = list(_REQUEST.messages)
    await run_loop(spec(provider, toolkit(echo)), messages)

    first = next(message for message in messages if message.tool_calls)
    assert "codex-only" in json.dumps(first.provider_data)
    assert messages[-1].meta.fallback_model == "api"
    assert traffic.order == ["usage", "chatgpt.com", "usage", "openrouter.ai"]
    body = json.loads(traffic.sends[-1].content)
    assert "codex-only" not in json.dumps(body)
    assert "previous_response_id" not in body
    assert any(item.get("type") == "function_call_output" and item["output"] == "sunny" for item in body["input"])
