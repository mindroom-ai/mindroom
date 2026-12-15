"""Exercise included-usage admission on the actual Codex dispatch path, with both HTTP endpoints mocked."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal
from unittest.mock import AsyncMock, Mock

import httpx
import httpx2
import pytest
import pytest_asyncio

from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.summarizer import summarize_chunk
from mindroom.history.summary_call import generate_compaction_summary
from mindroom.history.summary_fork import compaction_fork_request
from mindroom.llm.errors import (
    CODEX_INCLUDED_USAGE_BLOCKED,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ProviderError,
)
from mindroom.llm.media import Image
from mindroom.llm.messages import Message
from mindroom.llm.provider import complete
from mindroom.providers import registry
from mindroom.providers.openai import codex_usage
from mindroom.providers.openai.build import build_provider
from mindroom.providers.openai.codex_auth import user_codex_home, write_codex_auth
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.history_helpers import _completed_run, _summarizer
from tests.providers.golden_support import PacedBytes, encoded_response, httpx2_transport, sse_response
from tests.providers.openai_family_support import unsigned_jwt
from tests.providers.test_openai_family_wire import _completed, _item_event, _responses_reply, _text_events
from tests.test_codex_user_auth import _ALICE, _REQUEST, _encrypted_paths

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider

_EXTRA = {"auth_scope": "user", "connection": "work", "require_included_usage": True}
_WINDOW = {"used_percent": 100, "limit_window_seconds": 604800, "reset_after_seconds": 60, "reset_at": 2000000000}
_ALLOWED = {"allowed": True, "limit_reached": False, "primary_window": None, "secondary_window": _WINDOW}
_DENIED = {**_ALLOWED, "allowed": False, "limit_reached": True, "secondary_window": {**_WINDOW, "used_percent": 0}}
_EXTRA_LIMIT = {"limit_name": "Other Codex limit", "metered_feature": "other", "rate_limit": _ALLOWED}
_PAYLOAD = {"plan_type": "pro", "account_id": "acct-work", "rate_limit": _ALLOWED}


@dataclass
class _Traffic:
    usage: list[httpx.Response | httpx.HTTPError | asyncio.Event] = field(default_factory=list)
    replies: list[httpx.Response] = field(default_factory=list)
    checks: list[httpx.Request] = field(default_factory=list)
    sends: list[httpx2.Request] = field(default_factory=list)
    paid: bool = False
    order: list[str] = field(default_factory=list)


def _model(extra: dict[str, object], **kwargs: object) -> ModelConfig:
    return ModelConfig.model_validate({"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": extra, **kwargs})


def _guarded_provider(paths: RuntimePaths, **model_kwargs: object) -> ModelProvider:
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    config = Config(models={"default": _model(_EXTRA, **model_kwargs)})
    return registry.build_model_provider(config, paths, execution_identity=identity)


def _login(paths: RuntimePaths, connection: str) -> str:
    token = unsigned_jwt({"exp": 4102444800, "sub": connection})
    write_codex_auth(
        user_codex_home(paths.storage_root, _ALICE, connection),
        {
            "auth_mode": "chatgpt",
            "tokens": {"access_token": token, "account_id": f"acct-{connection}", "refresh_token": "fake-refresh"},
        },
        credentials_manager=get_runtime_credentials_manager(paths),
    )
    return f"Bearer {token}"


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
        return answer

    class UsageClient(httpx.AsyncClient):
        def __init__(self, *, timeout: float, follow_redirects: bool) -> None:
            super().__init__(timeout=timeout, follow_redirects=follow_redirects, transport=httpx.MockTransport(check))

    def send(request: httpx2.Request) -> httpx.Response:
        allowed = {"https://chatgpt.com/backend-api/codex/responses"}
        if calls.paid:
            allowed.update(
                {
                    "https://api.openai.com/v1/responses",
                    "https://api.openai.com/v1/chat/completions",
                    "https://openrouter.ai/api/v1/responses",
                    "https://openrouter.ai/api/v1/chat/completions",
                },
            )
        assert str(request.url) in allowed
        calls.order.append(request.url.host)
        calls.sends.append(request)
        return calls.replies.pop(0) if calls.replies else answer

    answer = encoded_response(_responses_reply(*_text_events("Answered"), _completed()))
    monkeypatch.setattr(httpx, "AsyncClient", UsageClient)
    async with httpx2.AsyncClient(transport=httpx2_transport(send)) as client:
        monkeypatch.setattr(
            registry,
            "build_openai_provider",
            lambda m, r: build_provider(m, replace(r, http_client=client)),
        )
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
        (_EXTRA, {"fallbacks": ["paid"]}, "fallback"),
    ],
)
def test_guard_rejects_ineligible_models(extra: dict[str, object], kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _model(extra, **kwargs)


@pytest.mark.parametrize("extra", [{"auth_scope": "user"}, {"codex_home": "/unused"}], ids=["unnamed-user", "shared"])
def test_disabled_guard_allows_unnamed_codex_models(extra: dict[str, object]) -> None:
    model = _model({**extra, "require_included_usage": False}, fallbacks=["api"])
    assert not model.requires_included_usage


def test_guard_config_has_no_unguarded_fallbacks() -> None:
    guarded = _model(_EXTRA, context_window=100_000)
    unguarded = _model({**_EXTRA, "require_included_usage": False}, context_window=100_000)
    with pytest.raises(ValueError, match=r"must agree.*require_included_usage"):
        Config(models={"default": guarded, "other": unguarded})
    config = Config(models={"default": guarded, "sol": guarded})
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
    assert not plan.compaction_fallbacks
    retained = Config(models={"default": unguarded})
    plan = resolve_history_preparation_inputs(
        config=config,
        history_settings=history,
        active_model_name="default",
        active_config=retained,
    ).execution_plan
    assert not plan.can_summarize_on_active_connection
    assert plan.unavailable_reason == "active_connection_changed"
    priced = _model(_EXTRA, pricing={"input": 1, "output": 1})
    with pytest.raises(ValueError, match=r"budgets\.fallback_model"):
        Config(
            models={"default": priced, "api": _model({}, provider="openai")},
            budgets=BudgetsConfig(fallback_model="api"),
        )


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
            for key, value in (("reset_after_seconds", True), ("reset_at", "2000000000"), ("used_percent", -1))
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
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    identity = build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)
    provider = registry.build_single_model_provider(
        Config(models={"default": _model(_EXTRA)}),
        paths,
        execution_identity=identity,
    )
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD | answer) if isinstance(answer, dict) else answer)
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    on_send = AsyncMock()
    with pytest.raises(ProviderError, match="Could not verify Codex included usage") as error:
        await complete(provider, replace(_REQUEST, on_send=on_send))
    assert type(error.value) is ProviderError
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
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    payload = _PAYLOAD | {
        "plan_type": "business",
        "spend_control": {"reached": False, "individual_limit": individual_limit},
    }
    traffic.usage.append(httpx.Response(200, json=payload))

    await complete(_guarded_provider(paths), _REQUEST)

    assert traffic.order == ["usage", "chatgpt.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 503])
async def test_blocked_check_does_not_retry_without_inline_media(
    tmp_path: Path,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    refresh = Mock()
    monkeypatch.setattr(httpx, "post", refresh)
    provider = _guarded_provider(paths)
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
    assert len(traffic.checks) == attempts
    on_send.assert_not_awaited()
    assert traffic.sends == []
    refresh.assert_not_called()
    assert "This attempt was not sent" in str(error.value)
    assert "upstream private detail" not in str(error.value)
    if status in (401, 403):
        assert "reconnect your Codex sign-in in Connections" in str(error.value)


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
    [(0.6, True, 2), (0.2, False, 2), (0.2, True, 1)],
    ids=["two-stalled-reads", "fast-503-then-stall", "first-stalled-read"],
)
async def test_model_deadline_does_not_restart_allowance_check(
    tmp_path: Path,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    deadline_seconds: float,
    first_stalls: bool,
    checks: int,
    owner: Literal["idle", "compaction"],
) -> None:
    monkeypatch.setattr(codex_usage, "_USAGE_TIMEOUT_SECONDS", 0.4)
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    provider = _guarded_provider(paths, stream_idle_timeout_seconds=deadline_seconds)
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

    assert error.value.code == CODEX_INCLUDED_USAGE_BLOCKED
    assert len(traffic.checks) == checks
    assert traffic.sends == []


@pytest.mark.asyncio
async def test_compaction_deadline_after_grant_is_an_ordinary_timeout(tmp_path: Path, traffic: _Traffic) -> None:
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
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
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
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
    provider = _guarded_provider(paths, stream_idle_timeout_seconds=0.4 if status == "stall" else None)
    if status == "stall":
        error = sse_response([{}], pause_seconds=2)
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
