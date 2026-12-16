"""Verify paid overflow through the guarded registry pipeline without real provider calls."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from collections import UserDict
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import httpx
import pytest

from mindroom.agent_loop.model_loop import ContinueText, LoopHooks, LoopState
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.budgets.monitor import BudgetMonitor
from mindroom.budgets.run_budget import RunCostBudget, run_cost_budget_scope
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.history.summary_fork import compaction_fork_request
from mindroom.llm.errors import CODEX_INCLUDED_USAGE_BLOCKED, MISSING_API_KEY, QUOTA_EXHAUSTED, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import PaidOverflowHistory, complete
from mindroom.participation import ParticipationGate
from mindroom.participation_hook import participation_hook
from mindroom.providers import registry
from mindroom.providers.pipeline import connectivity, retry
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.runtime_context import DetachedRequesterContext
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.agent_loop.helpers import echo, run_loop, run_record, spec, toolkit
from tests.providers.golden_support import PacedBytes, encoded_response
from tests.providers.test_openai_family_wire import (
    _REASONING_ITEM,
    _SERVER_ERROR,
    _chat_reply,
    _chunk,
    _completed,
    _item_event,
    _response,
    _responses_reply,
    _text_events,
)
from tests.test_codex_allowance_guard import _DENIED, _EXTRA, _EXTRA_LIMIT, _PAYLOAD, _SAFE_PAYLOAD, _login
from tests.test_codex_allowance_guard import traffic as traffic  # noqa: PLC0414 - share the transport fixture
from tests.test_codex_user_auth import _ALICE, _REQUEST, _encrypted_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.ai_policy import AIPurpose
    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, ModelRequest, TurnCompleted
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.test_codex_allowance_guard import _Traffic

_PAID = ["direct", "broker"]
_BROKER_ONLY = ["broker"]
_LEGACY_PAID = {"openai": "direct", "openrouter": "broker"}
_EXHAUSTED = _PAYLOAD | {"rate_limit": _DENIED, "rate_limit_reached_type": {"type": "rate_limit_reached"}}
_DEFAULT_EXHAUSTED = _EXHAUSTED | {"rate_limit_reached_type": {"type": "rate_limit_reached", "details": "default"}}


def _models() -> dict[str, dict[str, Any]]:
    return {
        "default": {
            "provider": "openai-codex",
            "id": "openai-codex/gpt-5.6",
            "extra_kwargs": _EXTRA | {"paid_overflow": _PAID.copy()},
        },
        "direct": {"provider": "openai", "id": "gpt-5.6-sol", "api": "responses", "api_key": "fake"},
        "broker": {"provider": "openrouter", "id": "openai/gpt-5.6-sol", "api": "responses", "api_key": "fake"},
    }


def _identity(paths: RuntimePaths) -> ToolExecutionIdentity:
    return build_requester_execution_identity(agent_name="agent", runtime_paths=paths, requester_id=_ALICE)


def _provider(paths: RuntimePaths, config: Config | None = None) -> ModelProvider:
    return registry.build_model_provider(
        config if config is not None else Config.model_validate({"models": _models()}),
        paths,
        execution_identity=_identity(paths),
    )


def _reply_request() -> ModelRequest:
    """Give direct pipeline tests the fresh send history a real reply step supplies."""
    return replace(_REQUEST, paid_overflow_history=PaidOverflowHistory())


@pytest.mark.parametrize(
    ("authored", "expected"),
    [
        (["broker", "direct", "broker2"], ["broker", "direct", "broker2"]),
        ({"openrouter": "broker", "openai": "direct"}, ["direct", "broker"]),
        ({"openai": "direct", "openrouter": None}, ["direct"]),
    ],
)
def test_paid_overflow_normalizes_only_the_loaded_config(
    authored: list[str] | dict[str, str | None],
    expected: list[str],
) -> None:
    models = _models()
    models["broker2"] = models["broker"] | {"api_key": "other-fake"}
    models["direct"]["extra_kwargs"] = {"request_params": UserDict({"extra_body": UserDict({"temperature": 0.3})})}
    guarded = ModelConfig.model_validate(models["default"])
    assert guarded.extra_kwargs is not None
    guarded.extra_kwargs["paid_overflow"] = authored

    config = Config.model_validate({"models": models | {"default": guarded}})

    assert config.paid_overflow_references("default") == expected
    assert config.model_dump()["models"]["default"]["extra_kwargs"]["paid_overflow"] == expected
    assert guarded.extra_kwargs["paid_overflow"] is authored


@pytest.mark.parametrize("settings", [_EXTRA, {}], ids=["guarded", "unguarded"])
def test_top_level_null_disables_paid_overflow(tmp_path: Path, settings: dict[str, object]) -> None:
    models = _models()
    extra = settings | {"paid_overflow": None}
    authored = ModelConfig.model_validate(models["default"] | {"extra_kwargs": extra})

    config = validate_config_with_runtime({"models": models | {"default": authored}}, _encrypted_paths(tmp_path))

    assert config.paid_overflow_references("default") == []
    assert config.models["default"].extra_kwargs == (settings or None)
    assert authored.extra_kwargs == extra


@pytest.mark.parametrize(
    ("name", "patch"),
    [
        ("default", {"provider": "openai", "extra_kwargs": {"paid_overflow": _PAID}}),
        ("direct", {"extra_kwargs": {"paid_overflow": None}}),
        ("default", {"extra_kwargs": _EXTRA | {"require_included_usage": False, "paid_overflow": _BROKER_ONLY}}),
        *(
            ("default", {"extra_kwargs": _EXTRA | {"paid_overflow": paid}})
            for paid in (
                [],
                ["broker", "broker"],
                ["default"],
                ["direct@high"],
                ["missing"],
                [123],
                {},
                {"openai": "broker", "openrouter": "direct"},
                {"openrouter": None},
                _LEGACY_PAID | {"openai": None},
                _LEGACY_PAID | {"openai": ""},
                _LEGACY_PAID | {"openai": 123},
            )
        ),
        *(
            ("default", {"extra_kwargs": _EXTRA | {"paid_overflow": _LEGACY_PAID | patch}})
            for patch in (
                {"openai": "missing"},
                {"openai": "default"},
                {"openrouter": "direct"},
                {"openai": "direct@high"},
                {"skip": True},
            )
        ),
        ("direct", {"id": "other"}),
        ("direct", {"provider": "anthropic", "api": None}),
        ("direct", {"host": "https://example.org"}),
        ("direct", {"fallbacks": ["broker"]}),
        ("direct", {"extra_kwargs": {"paid_overflow": _PAID}}),
        *(
            pytest.param(
                "direct",
                ModelConfig.model_validate(_models()["direct"]).model_copy(update={"extra_kwargs": {key: value}}),
                id=f"prebuilt-target-invalid-{key}",
            )
            for key, value in (("base_url", 123), ("client_params", ["invalid"]))
        ),
        ("direct", {"extra_kwargs": {"client_params": {"base_url": "https://api.openai.com.example.org/v1"}}}),
        ("direct", {"extra_kwargs": {"client_params": {"provider": {"base_url": "https://example.org"}}}}),
        ("direct", {"api": "chat_completions", "extra_kwargs": {"request_params": [["model", "other"]]}}),
        *(
            pytest.param(name, {"extra_kwargs": extra | override}, id=f"{name}-model-override-{layer}")
            for name, extra in (("default", _EXTRA | {"paid_overflow": _PAID}), ("direct", {}))
            for layer, override in (
                ("params", {"request_params": {"model": "other"}}),
                ("body", {"extra_body": {"model": "other"}}),
                ("params-body", {"request_params": {"extra_body": {"model": "other"}}}),
                ("invalid-body", {"extra_body": []}),
                ("invalid-params-body", {"request_params": {"extra_body": []}}),
            )
        ),
        ("broker", {"id": "other/gpt-5.6-sol"}),
        ("broker", {"extra_kwargs": {"request_params": {"route": "fallback"}}}),
        ("broker", {"extra_kwargs": {"request_params": UserDict({"route": "fallback"})}}),
        ("broker", {"extra_kwargs": {"extra_body": UserDict({"route": "fallback"})}}),
        ("broker", {"extra_kwargs": {"request_params": UserDict({"extra_body": UserDict({"route": "fallback"})})}}),
        ("broker", {"extra_kwargs": {"extra_body": {"models": ["other"]}}}),
        ("broker", {"extra_kwargs": {"client_params": {"data_residency": "eu"}}}),
    ],
)
def test_invalid_overflow_config(name: str, patch: dict[str, object] | ModelConfig) -> None:
    models = _models()
    target = patch if isinstance(patch, ModelConfig) else models[name] | patch
    with pytest.raises(ValueError, match="paid_overflow"):
        Config.model_validate({"models": models | {name: target}})


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_overflow_starts_with_the_selected_subscription(tmp_path: Path, traffic: _Traffic, allowed: bool) -> None:
    paths = _encrypted_paths(tmp_path)
    token = _login(paths, "work")
    agent = spec(_provider(paths))
    traffic.paid = True
    # The official authenticated payload need not echo the account selected by the request header.
    payload = (_PAYLOAD if allowed else _DEFAULT_EXHAUSTED).copy()
    del payload["account_id"]
    traffic.usage.extend([httpx.Response(200, json=payload), httpx.Response(200, json=_PAYLOAD)])

    messages = list(_REQUEST.messages)
    _, record = await run_loop(agent, messages)
    assert record.content == "Answered"
    assert messages[-1].meta.fallback_model == (None if allowed else "direct")
    messages = list(_REQUEST.messages)
    await run_loop(agent, messages)
    assert messages[-1].meta.fallback_model is None
    assert traffic.order == ["usage", "chatgpt.com" if allowed else "api.openai.com", "usage", "chatgpt.com"]
    assert all(check.headers["ChatGPT-Account-Id"] == "acct-work" for check in traffic.checks)
    assert all(check.headers["Authorization"] == token for check in traffic.checks)
    assert all("paid_overflow" not in json.loads(req.content) for req in traffic.sends)


@pytest.mark.asyncio
async def test_next_overflow_eligible_step_rechecks_a_warm_allowance(paths: RuntimePaths, traffic: _Traffic) -> None:
    models = _models()
    models["default"]["extra_kwargs"]["paid_overflow"] = {"openai": "direct"}
    provider = _provider(paths, Config.model_validate({"models": models}))
    traffic.usage.insert(0, httpx.Response(200, json=_SAFE_PAYLOAD))

    first = await complete(provider, _reply_request())
    assert first.message.meta.fallback_model is None

    second = await complete(provider, _reply_request())
    assert second.message.meta.fallback_model == "direct"
    assert second.message.content == "Answered"
    assert traffic.order == ["usage", "chatgpt.com", "usage", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch",
    [
        {"rate_limit": _PAYLOAD["rate_limit"]},
        {"rate_limit": _PAYLOAD["rate_limit"], "additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": _DENIED}]},
        {"additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": {}}]},
        {"spend_control": {"reached": True}},
        {"spend_control": {"reached": 0}},
        {"rate_limit_reached_type": {"type": "spend_limit_reached"}},
        {"rate_limit_reached_type": {"type": "rate_limit_reached", "details": "other"}},
        {"rate_limit_reached_type": {"type": "rate_limit_reached", "details": None}},
        {"rate_limit_reached_type": {"type": "rate_limit_reached", "details": "default", "other": True}},
        {"rate_limit_upsell": {}},
        {"account_id": "another-account"},
        {"rate_limit": _DENIED | {"limit_reached": False}},
        401,
        503,
        "stall",
    ],
)
async def test_unverified_exhaustion_never_authorizes_paid_sends(
    tmp_path: Path,
    traffic: _Traffic,
    patch: dict[str, object] | int | str,
) -> None:
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    models = _models()
    models["default"]["stream_idle_timeout_seconds"] = 0.2
    provider = _provider(paths, Config.model_validate({"models": models}))
    traffic.paid = True
    if isinstance(patch, dict):
        traffic.usage.append(httpx.Response(200, json=_DEFAULT_EXHAUSTED | patch))
    elif patch == "stall":
        traffic.usage.append(asyncio.Event())
    else:
        assert isinstance(patch, int)
        traffic.usage.extend(httpx.Response(patch) for _ in range(2))
    with pytest.raises(ProviderError) as failed:
        await complete(provider, _reply_request())
    assert (type(failed.value), failed.value.code) == (ProviderError, CODEX_INCLUDED_USAGE_BLOCKED)
    assert traffic.order == ["usage"] * (2 if patch == 503 else 1)


def _reject(
    status: int,
    code: str | None = None,
    *,
    error_type: str | None = None,
    message: str = "Rejected",
) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"message": message, "code": code, "type": error_type}},
        headers={"Retry-After": "0.001"},
    )


@pytest.fixture
def paths(tmp_path: Path, traffic: _Traffic) -> RuntimePaths:
    runtime = _encrypted_paths(tmp_path)
    _login(runtime, "work")
    traffic.paid = True
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))
    return runtime


def _ordered_models() -> dict[str, dict[str, Any]]:
    models = _models()
    models["default"]["extra_kwargs"]["paid_overflow"] = ["broker", "direct", "broker2"]
    models["broker2"] = models["broker"] | {"api_key": "last-fake"}
    models["broker"]["api_key"] = "first-fake"
    models["direct"]["api_key"] = "middle-fake"
    return models


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "code"), [(402, None), (429, None), (503, "service_unavailable")])
async def test_three_paid_aliases_send_in_order_with_their_own_credentials(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    code: str | None,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 0)
    models = _ordered_models()
    for model in models.values():
        model["reasoning"] = {"levels": ["medium", "high"], "default": "medium"}
    config = Config.model_validate({"models": models})
    provider = registry.build_model_provider(config, paths, "default@high", execution_identity=_identity(paths))
    traffic.replies.extend([_reject(status, code), _reject(402)])

    turn = await complete(provider, _reply_request())

    assert turn.message.meta.fallback_model == "broker2@high"
    assert traffic.order == ["usage", "openrouter.ai", "api.openai.com", "openrouter.ai"]
    assert [send.headers["authorization"] for send in traffic.sends] == [
        "Bearer first-fake",
        "Bearer middle-fake",
        "Bearer last-fake",
    ]
    assert [json.loads(send.content)["reasoning"]["effort"] for send in traffic.sends] == ["high"] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "patch"),
    [
        (402, {}),
        (402, {"metadata": {"provider_name": "upstream"}}),
        (402, {"metadata": {"provider_name": None, "raw": "Upstream error"}}),
        (402, {"metadata": {"provider_name": None, "unknown": True}}),
        (402, {"message": "Provider returned error"}),
        (402, {"message": "Upstream request timed out"}),
        (429, {"message": "Rate limited"}),
        (503, {"code": "service_unavailable", "message": "Unavailable"}),
    ],
)
async def test_broker_credit_gate_metadata(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    patch: dict[str, object],
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 0)
    provider = _provider(paths, Config.model_validate({"models": _ordered_models()}))
    error = {
        "code": status,
        "message": "This request requires more credits, or fewer max_tokens.",
        "metadata": {"provider_name": None},
    } | patch
    traffic.replies.append(httpx.Response(status, json={"error": error}))

    if status == 402 and not patch:
        assert (await complete(provider, _reply_request())).message.meta.fallback_model == "direct"
        assert traffic.order == ["usage", "openrouter.ai", "api.openai.com"]
    else:
        with pytest.raises(ProviderError) as failed:
            await complete(provider, _reply_request())
        assert failed.value.status_code == status
        assert traffic.order == ["usage", "openrouter.ai"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("api", "retries"), [("chat_completions", 0), ("responses", 1)])
async def test_wrapped_middle_rejection_blocks_the_next_alias(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    api: str,
    retries: int,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", retries)
    models = _ordered_models()
    models["default"]["extra_kwargs"]["paid_overflow"] = ["broker", "broker2", "direct"]
    models["broker2"]["api"] = api
    # Neither the matching outer 503 nor the final clean 503 settles the upstream's first attempt.
    wrapped = _reject(503, "503", error_type="service_unavailable", message="Provider returned error")
    body = wrapped.json()
    body["error"]["metadata"] = {"raw": '{"error":{"code":504,"message":"Upstream failure"}}'}
    traffic.replies.extend([_reject(402), httpx.Response(503, json=body, headers=wrapped.headers)])
    traffic.replies.extend(_reject(503, "service_unavailable") for _ in range(retries))
    provider = _provider(paths, Config.model_validate({"models": models}))

    with pytest.raises(ProviderError) as failed:
        await complete(provider, _reply_request())

    assert failed.value.status_code == 503
    assert len(traffic.sends) == 2 + retries
    assert [send.headers["authorization"] for send in traffic.sends] == [
        "Bearer first-fake",
        *["Bearer last-fake"] * (1 + retries),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True], ids=["plain-text", "status-code-only"])
async def test_broker_gateway_503_blocks_paid_overflow_even_after_clean_retry(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    structured: bool,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    models = _models()
    models["default"]["extra_kwargs"]["paid_overflow"] = ["broker", "direct"]
    message = "upstream connect error or disconnect/reset before headers. reset reason: connection termination"
    gateway = (
        _reject(503, "503", message=message)
        if structured
        else httpx.Response(503, text=message, headers={"Retry-After": "0.001"})
    )
    traffic.replies.extend([gateway, _reject(402)])

    with pytest.raises(ProviderError) as failed:
        await complete(_provider(paths, Config.model_validate({"models": models})), _reply_request())

    assert failed.value.status_code == 402
    assert traffic.order == ["usage", "openrouter.ai", "openrouter.ai"]


@pytest.mark.asyncio
async def test_middle_policy_denial_after_a_paid_send_stops_the_chain(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    models = _ordered_models()
    for model in models.values():
        model["tags"] = ["allowed"]
    options = {"ai_policy": {"default": ["allowed"]}}
    config = Config.model_validate({"models": models, **options})
    live = config
    models["direct"]["tags"] = []
    denied = Config.model_validate({"models": models, **options})

    def reload_on_retry(*_args: object, **_kwargs: object) -> None:
        nonlocal live
        live = denied

    monkeypatch.setattr(retry, "_log_retry", reload_on_retry)
    traffic.replies.extend([_reject(402), _reject(429)])
    with (
        detached_requester_context(replace(_budget_context(config, paths, None), config_provider=lambda: live)),
        pytest.raises(ProviderError),
    ):
        await complete(_provider(paths, config), _reply_request())

    assert traffic.order == ["usage", "openrouter.ai", "api.openai.com"]
    assert len(traffic.sends) == 2


@pytest.mark.asyncio
async def test_paid_sdk_does_not_follow_redirects_but_ordinary_use_of_the_alias_does(
    paths: RuntimePaths,
    traffic: _Traffic,
) -> None:
    config = Config.model_validate({"models": _ordered_models()})

    def redirect() -> httpx.Response:
        return httpx.Response(307, headers={"Location": "/api/v1/chat/completions"})

    traffic.replies.append(redirect())
    with pytest.raises(ProviderError) as failed:
        await complete(_provider(paths, config), _reply_request())
    assert failed.value.status_code == 307
    assert len(traffic.sends) == 1

    traffic.replies.append(redirect())
    direct_use = registry.build_model_provider(config, paths, "broker")
    assert (await complete(direct_use, _REQUEST)).message.content == "Answered"
    assert [send.url.path for send in traffic.sends] == [
        "/api/v1/responses",
        "/api/v1/responses",
        "/api/v1/chat/completions",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False])
@pytest.mark.parametrize("nested", [False, True])
async def test_openrouter_only_requires_verified_exhaustion(
    paths: RuntimePaths,
    traffic: _Traffic,
    verified: bool,
    nested: bool,
) -> None:
    models = _models()
    del models["direct"]
    del models["broker"]["api"]  # Use OpenRouter's default Chat Completions transport.
    models["default"]["extra_kwargs"]["paid_overflow"] = {"openrouter": "broker"}
    preferences = {"extra_body": {"provider": {"only": ["openai"]}}}
    models["broker"]["extra_kwargs"] = {"request_params": preferences} if nested else preferences
    for model in models.values():
        model["reasoning"] = {"levels": ["medium", "high"], "default": "medium"}
    config = validate_config_with_runtime({"models": models}, paths)
    provider = registry.build_model_provider(config, paths, "default@high", execution_identity=_identity(paths))
    if not verified:
        traffic.usage[0] = httpx.Response(200, json=_EXHAUSTED | {"plan_type": "unknown"})
        with pytest.raises(ProviderError) as failed:
            await complete(provider, _reply_request())
        assert failed.value.code == CODEX_INCLUDED_USAGE_BLOCKED
        assert traffic.order == ["usage"]
        return

    traffic.replies.append(encoded_response(_chat_reply(_chunk({"content": "Answered"}, finish_reason="stop"))))
    turn = await complete(provider, _reply_request())
    assert (turn.message.content, turn.message.meta.fallback_model) == ("Answered", "broker@high")
    assert traffic.order == ["usage", "openrouter.ai"]
    (send,) = traffic.sends
    assert send.url.path == "/api/v1/chat/completions"
    body = json.loads(send.content)
    assert body["reasoning_effort"] == "high"
    assert body["provider"] == {"only": ["openai"]}


@pytest.mark.asyncio
async def test_participation_cannot_charge_paid_overflow(paths: RuntimePaths, traffic: _Traffic) -> None:
    provider = _provider(paths)
    gate = ParticipationGate()
    silent = '{"action":"stay_silent","reason":"Humans are talking to each other."}'
    traffic.replies.append(encoded_response(_responses_reply(*_text_events(silent), _completed())))
    hooks = LoopHooks(before_request=(participation_hook(gate, provider),))

    _, record = await run_loop(spec(provider), list(_REQUEST.messages), hooks=hooks)

    assert traffic.order == ["usage"]
    assert gate.is_silent
    assert not record.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "fields"),
    [
        (429, {}),
        (402, {}),
        (503, {"code": "service_unavailable"}),
        pytest.param(
            503,
            {"error_type": "server_error", "message": "The server is overloaded or not ready yet."},
            id="503-openai-overload",
        ),
    ],
)
async def test_openrouter_requires_an_explicit_uncommitted_openai_rejection(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    fields: dict[str, str],
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    models = _models()
    for model in models.values():
        model["reasoning"] = {"levels": ["medium", "high"], "default": "medium"}
    config = Config.model_validate({"models": models})
    provider = registry.build_model_provider(config, paths, "default@high", execution_identity=_identity(paths))
    sends = 1 if status == 402 else 2
    traffic.replies.extend(_reject(status, **fields) for _ in range(sends))
    request = replace(
        _reply_request(),
        refused_routes={"direct:openai:gpt-5.6-sol:", "broker:openrouter:openai/gpt-5.6-sol:"},
    )

    turn = await complete(provider, request)

    assert turn.message.meta.fallback_model == "broker@high"
    assert traffic.order == ["usage", *(["api.openai.com"] * sends), "openrouter.ai"]
    assert [json.loads(req.content)["reasoning"]["effort"] for req in traffic.sends] == ["high"] * (sends + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "fields", "final_status"),
    [
        (500, {}, 500),
        (502, {}, 503),  # A later explicit rejection cannot resolve the earlier gateway failure.
        (504, {}, 504),
        (408, {}, 503),
        (409, {}, 503),
        (401, {}, None),
        (400, {"code": "insufficient_quota"}, None),
        (503, {"code": "insufficient_quota"}, None),  # Status and classification disagree.
        (429, {"code": "invalid_api_key"}, 429),
        (503, {"code": "internal_server_error"}, 503),
        (503, {"error_type": "server_error", "message": "The server had an error while processing your request."}, 503),
        (503, {"code": "UPSTREAM_TIMEOUT"}, 503),
        (503, {"code": "server_error", "error_type": "vector_store_timeout"}, 503),
        (503, {"message": "Upstream request timed out"}, 503),
    ],
)
async def test_nonqualifying_openai_http_errors_never_authorize_openrouter(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    fields: dict[str, str],
    final_status: int | None,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    traffic.replies.append(_reject(status, **fields))
    if final_status is not None:
        traffic.replies.append(_reject(final_status, "service_unavailable" if final_status == 503 else None))

    with pytest.raises(ProviderError) as failed:
        await complete(_provider(paths), _reply_request())

    assert failed.value.status_code == (final_status or status)
    assert traffic.order == ["usage", "api.openai.com"] + ["api.openai.com"] * (final_status is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["responses", "chat_completions"])
async def test_statusless_sse_failure_blocks_openrouter_after_http_rejection(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    api: str,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    monkeypatch.setattr(retry, "_retry_delay_seconds", lambda _: 0.0)
    models = _models()
    models["direct"]["api"] = api
    error_stream = (
        _responses_reply(_SERVER_ERROR)
        if api == "responses"
        else _chat_reply({"data": {"error": {"code": "server_error", "message": "Interrupted"}}})
    )
    traffic.replies.extend([encoded_response(error_stream), _reject(503, "service_unavailable")])
    provider = _provider(paths, Config.model_validate({"models": models}))

    with pytest.raises(ProviderError) as failed:
        await complete(provider, _reply_request())

    assert failed.value.status_code == 503
    assert traffic.order == ["usage", "api.openai.com", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["policy", "size", "effective_endpoint", "missing_key"])
async def test_unavailable_direct_route_is_never_skipped(paths: RuntimePaths, traffic: _Traffic, block: str) -> None:
    models = _models()
    options: dict[str, object] = {}
    if block == "policy":
        options["ai_policy"] = {"default": ["allowed"]}
        models["default"]["tags"] = models["broker"]["tags"] = ["allowed"]
    elif block == "size":
        models["direct"]["context_window"] = 1
    elif block == "missing_key":
        del models["direct"]["api_key"]
    else:
        paths = replace(paths, env_file_values={"OPENAI_BASE_URL": "https://api.openai.com@proxy.example.org/v1"})
        with pytest.raises(ValueError, match="paid_overflow targets must use the official"):
            validate_config_with_runtime({"models": models}, paths)
    provider = _provider(paths, Config.model_validate({"models": models, **options}))
    with pytest.raises(
        ProviderError,
        match=None if block == "missing_key" else "included usage is exhausted",
    ) as failed:
        await complete(provider, _reply_request())
    assert failed.value.code == (MISSING_API_KEY if block == "missing_key" else CODEX_INCLUDED_USAGE_BLOCKED)
    assert traffic.order == ["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("paid", [_PAID, _BROKER_ONLY], ids=["both", "broker-only"])
async def test_run_cap_blocks_unpriced_paid_overflow(
    paths: RuntimePaths,
    traffic: _Traffic,
    paid: list[str],
) -> None:
    models = _models()
    models["default"]["extra_kwargs"]["paid_overflow"] = paid
    provider = _provider(paths, Config.model_validate({"models": models}))
    with run_cost_budget_scope(RunCostBudget(10)), pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(provider, _reply_request())
    assert traffic.order == ["usage"]


def _budget_context(config: Config, paths: RuntimePaths, monitor: BudgetMonitor | None) -> DetachedRequesterContext:
    return DetachedRequesterContext(
        requester_id=_ALICE,
        config=config,
        runtime_paths=paths,
        agent_reply_memberships=AgentReplyMembershipIndex(),
        config_provider=lambda: config,
        budget_monitor=monitor,
    )


async def _scanned_monitor(config: Config, paths: RuntimePaths) -> BudgetMonitor | None:
    if config.budgets is None:
        return None
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    await monitor._scan(requested=True)
    assert monitor.spend_ready_for(config)
    return monitor


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["missing", "cold", "ready", "capped"])
async def test_paid_overflow_requires_ready_monthly_spend_for_a_persisted_cap(
    paths: RuntimePaths,
    traffic: _Traffic,
    state: str,
) -> None:
    models = _models()
    models["direct"]["pricing"] = {"input": 1, "output": 1}
    config = Config.model_validate({"models": models, "budgets": {"fallback_model": "direct"}})
    monitor = BudgetMonitor(runtime_paths=paths, config_provider=lambda: config)
    monitor.caps.set(_ALICE, 10, updated_by=_ALICE, now=monitor.clock())
    if state in {"ready", "capped"}:
        await monitor._scan(requested=True)
        assert monitor.spend_ready_for(config)
        if state == "capped":
            monitor.response_finished(_ALICE, 10, monitor.clock())
    provider = _provider(paths, config)

    with detached_requester_context(_budget_context(config, paths, None if state == "missing" else monitor)):
        if state == "ready":
            await complete(provider, _reply_request())
        else:
            with pytest.raises(ProviderError, match="included usage is exhausted"):
                await complete(provider, _reply_request())
    assert traffic.order == (["usage", "api.openai.com"] if state == "ready" else ["usage"])


@pytest.mark.asyncio
@pytest.mark.parametrize("retained_rate", [None, 1, 2], ids=["missing", "unchanged", "different"])
async def test_capped_paid_overflow_requires_matching_price_after_reload(
    paths: RuntimePaths,
    traffic: _Traffic,
    retained_rate: int | None,
) -> None:
    models = _models()
    budgets = {"monthly_limit_usd": 10, "fallback_model": "direct"}
    if retained_rate is not None:
        models["direct"]["pricing"] = {"input": retained_rate, "output": 1}
    retained = Config.model_validate({"models": models, "budgets": budgets})
    provider = _provider(paths, retained)
    models["direct"]["pricing"] = {"input": 1, "output": 1}
    live = Config.model_validate({"models": models, "budgets": budgets})
    context = replace(
        _budget_context(retained, paths, await _scanned_monitor(live, paths)),
        config_provider=lambda: live,
    )

    with detached_requester_context(context):
        if retained_rate == 1:
            await complete(provider, _reply_request())
        else:
            with pytest.raises(ProviderError, match="included usage is exhausted"):
                await complete(provider, _reply_request())
    assert traffic.order == (["usage", "api.openai.com"] if retained_rate == 1 else ["usage"])


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", ["monthly", "run"])
async def test_cap_meters_paid_routes_by_model_identity(paths: RuntimePaths, traffic: _Traffic, cap: str) -> None:
    models = _models()
    # A price on another alias for the direct route counts, but does not price an OpenRouter send.
    models["priced_alias"] = models["direct"] | {"pricing": {"input": 1, "output": 1}}
    budgets = {"monthly_limit_usd": 10, "fallback_model": "direct"} if cap == "monthly" else None
    config = Config.model_validate({"models": models, "budgets": budgets})
    provider = _provider(paths, config)
    traffic.replies.append(_reject(402, "insufficient_quota"))

    with (
        detached_requester_context(_budget_context(config, paths, await _scanned_monitor(config, paths))),
        run_cost_budget_scope(RunCostBudget(10) if cap == "run" else None),
        pytest.raises(ProviderError) as failed,
    ):
        await complete(provider, _reply_request())

    assert failed.value.code == QUOTA_EXHAUSTED
    assert traffic.order == ["usage", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cap", "route", "nested", "include_usage"),
    [
        ("monthly", "direct", False, None),
        ("monthly", "direct", False, True),
        ("run", "direct", True, False),
        ("run", "broker", False, False),
        (None, "direct", False, None),
        ("run", "direct", True, True),
    ],
)
async def test_paid_chat_requires_wire_usage_under_a_cap(
    paths: RuntimePaths,
    traffic: _Traffic,
    cap: str | None,
    route: str,
    nested: bool,
    include_usage: bool | None,
) -> None:
    models = _models()
    options = {"include_obfuscation": False} if include_usage is None else {"include_usage": include_usage}
    extra = {"extra_body": {"stream_options": options}}
    models[route].update(api="chat_completions", extra_kwargs={"request_params": extra} if nested else extra)
    for model in ("direct", "broker"):
        models[model]["pricing"] = {"input": 1, "output": 1}
    budgets = {"monthly_limit_usd": 10, "fallback_model": "direct"} if cap == "monthly" else None
    config = Config.model_validate({"models": models, "budgets": budgets})
    provider = _provider(paths, config)
    order = ["usage"]
    if route == "broker":
        order.append("api.openai.com")
        traffic.replies.append(_reject(402))
    reply = _chat_reply(_chunk({"content": "Answered"}, finish_reason="stop"))
    if include_usage is not True:
        del reply["sse"][-2]  # The usage chunk was not requested.
    traffic.replies.append(encoded_response(reply))

    with (
        detached_requester_context(_budget_context(config, paths, await _scanned_monitor(config, paths))),
        run_cost_budget_scope(RunCostBudget(10) if cap == "run" else None),
    ):
        if cap is not None and include_usage is not True:
            with pytest.raises(ProviderError) as failed:
                await complete(provider, _reply_request())
            assert failed.value.code == (QUOTA_EXHAUSTED if route == "broker" else CODEX_INCLUDED_USAGE_BLOCKED)
        else:
            turn = await complete(provider, _reply_request())
            assert turn.message.metrics.reported == (include_usage is True)
            assert json.loads(traffic.sends[-1].content)["stream_options"] == options
            order.append("api.openai.com")
    assert traffic.order == order


@pytest.mark.asyncio
async def test_paid_responses_requires_streaming_under_a_cap(paths: RuntimePaths, traffic: _Traffic) -> None:
    models = _models()
    models["direct"].update(pricing={"input": 1, "output": 1}, extra_kwargs={"extra_body": {"stream": False}})
    config = Config.model_validate({"models": models})
    provider = _provider(paths, config)

    with run_cost_budget_scope(RunCostBudget(10)), pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(provider, _reply_request())
    assert traffic.order == ["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("cap", ["monthly", "run", "session"])
async def test_paid_route_rechecks_cap_after_retry_wait(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    cap: str,
) -> None:
    models = _models()
    models["direct"]["pricing"] = {"input": 1, "output": 1}
    ledger = RunCostBudget(10) if cap != "monthly" else None
    budget = ledger.for_send(5, 1) if cap == "session" and ledger is not None else ledger
    budgets = {"monthly_limit_usd": 10, "fallback_model": "direct"} if cap == "monthly" else None
    config = Config.model_validate({"models": models, "budgets": budgets})
    monitor = await _scanned_monitor(config, paths)
    models["direct"]["pricing"] = {"input": 2, "output": 1}
    reloaded = Config.model_validate({"models": models, "budgets": budgets})
    live = config

    def spend_or_reload() -> None:
        nonlocal live
        if ledger is None:
            live = reloaded
        else:
            ledger.record_spend("parallel-work", 10, is_child=True)

    def reload_on_retry(_error: ProviderError, *, delay_seconds: float, **_details: object) -> None:
        assert delay_seconds == 0.001
        asyncio.get_running_loop().call_soon(spend_or_reload)

    monkeypatch.setattr(retry, "_log_retry", reload_on_retry)
    provider = _provider(paths, config)
    traffic.replies.append(_reject(429))

    with (
        detached_requester_context(replace(_budget_context(config, paths, monitor), config_provider=lambda: live)),
        run_cost_budget_scope(budget),
        pytest.raises(ProviderError, match="included usage is exhausted"),
    ):
        await complete(provider, _reply_request())
    if budget is None:
        assert live is reloaded
        assert monitor is not None
        assert not monitor.spend_ready_for(live)
    else:
        assert budget.remaining_run_usd == 0
    assert traffic.order == ["usage", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["standalone", "single", "composer", "compaction", "warm", "pinned", "on_demand"])
async def test_other_requests_cannot_overflow(
    paths: RuntimePaths,
    traffic: _Traffic,
    mode: str,
) -> None:
    config = Config.model_validate({"models": _models()})
    identity = _identity(paths)
    builder = registry.build_single_model_provider if mode == "single" else registry.build_model_provider
    provider = (
        await registry.abuild_composer_model_provider(
            config,
            paths,
            "default",
            execution_identity=identity,
            budget_monitor=None,
            fallback_models=(),
        )
        if mode == "composer"
        else builder(config, paths, execution_identity=identity)
    )
    request = _REQUEST if mode == "standalone" else _reply_request()
    if mode == "compaction":
        request = compaction_fork_request(request, warm_only=False)
    else:
        request = replace(
            request,
            overrides=replace(request.overrides, warm_cache_only=mode == "warm", allow_fallbacks=mode != "pinned"),
            compact_on_demand=mode == "on_demand",
        )
    if mode == "on_demand":
        with pytest.raises(ValueError, match="does not support on-demand compaction"):
            await complete(provider, request)
        assert traffic.order == []
    else:
        with pytest.raises(ProviderError, match="included usage is exhausted"):
            await complete(provider, request)
        assert traffic.order == ["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["memory", "summary", "routing", "judgment", "speech"])
async def test_non_chat_purposes_do_not_inherit_paid_overflow(
    paths: RuntimePaths,
    traffic: _Traffic,
    purpose: AIPurpose,
) -> None:
    provider = registry.build_model_provider(
        Config.model_validate({"models": _models()}),
        paths,
        execution_identity=_identity(paths),
        purpose=purpose,
    )
    with pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(provider, _reply_request())
    assert traffic.order == ["usage"]


@pytest.mark.asyncio
async def test_memory_pipeline_keeps_ordinary_fallbacks(paths: RuntimePaths, traffic: _Traffic) -> None:
    models = _models()
    models["helper"] = models["direct"] | {"id": "gpt-5.6-terra", "fallbacks": ["direct"]}
    config = Config.model_validate({"models": models})
    provider = registry.build_model_provider(config, paths, "helper", purpose="memory")
    traffic.replies.append(_reject(402, "insufficient_quota"))

    turn = await complete(provider, _REQUEST)

    assert turn.message.meta.fallback_model == "direct"
    assert traffic.order == ["api.openai.com", "api.openai.com"]


@pytest.mark.asyncio
async def test_peer_mail_that_does_not_fit_preserves_paid_answer(paths: RuntimePaths, traffic: _Traffic) -> None:
    models = _models()
    models["direct"]["context_window"] = 4_000
    config = Config.model_validate({"models": models})
    provider = _provider(paths, config)
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))
    note = "Supporting detail. " * 2_000

    async def optional_input(state: LoopState) -> Message | None:
        return Message(role="user", content=note, ephemeral=True) if state.request_index else None

    async def continue_after_text(_state: LoopState, _turn: TurnCompleted) -> ContinueText:
        return ContinueText(requires_optional_input=True)

    messages = list(_REQUEST.messages)
    hooks = LoopHooks(optional_input=optional_input, continue_after_text=(continue_after_text,))
    _, record = await run_loop(spec(provider), messages, hooks=hooks)

    assert record.content == "Answered"
    assert all(message.content != note for message in messages)
    assert traffic.order == ["usage", "api.openai.com", "usage"]


def _output_limit_response() -> httpx.Response:
    response = _response("incomplete", [_REASONING_ITEM], incomplete_details={"reason": "max_output_tokens"})
    event = {"type": "response.incomplete", "sequence_number": 1, "response": response}
    return encoded_response(_responses_reply(event))


def _reconnect_on_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 0)
    monkeypatch.setattr(connectivity, "_probe_homeserver_reachable", AsyncMock(side_effect=[False, True]))
    monkeypatch.setattr(connectivity, "_PROBE_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(connectivity, "_JITTER_RANGE_SECONDS", (0.0, 0.0))


@pytest.mark.asyncio
@pytest.mark.parametrize("reissue", ["connectivity", "optional_tail", "output_limit"])
async def test_a_prior_codex_send_disqualifies_exhaustion_on_reissue(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    reissue: str,
) -> None:
    provider = _provider(paths)
    traffic.usage.insert(0, httpx.Response(200, json=_PAYLOAD))

    async def optional_input(_state: LoopState) -> Message:
        return Message(role="user", content="Optional tail")

    if reissue == "connectivity":
        _reconnect_on_drop(monkeypatch)
        traffic.replies.append(httpx.Response(200, stream=PacedBytes((), drop=True)))
        operation = run_loop(
            spec(provider),
            list(_REQUEST.messages),
            request_template=replace(_REQUEST, overrides=replace(_REQUEST.overrides, wait_for_connectivity=True)),
        )
    elif reissue == "output_limit":
        traffic.replies.append(_output_limit_response())
        operation = run_loop(
            spec(provider),
            list(_REQUEST.messages),
            hooks=LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output),
        )
    else:
        traffic.replies.append(_reject(400, "context_length_exceeded"))
        operation = run_loop(spec(provider), list(_REQUEST.messages), hooks=LoopHooks(optional_input=optional_input))
    with pytest.raises(ProviderError, match="included usage is exhausted"):
        await operation
    assert traffic.order == ["usage", "chatgpt.com", "usage"]


@pytest.mark.asyncio
async def test_direct_opened_stream_blocks_openrouter_after_reconnect(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reconnect_on_drop(monkeypatch)
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))
    traffic.replies.extend([httpx.Response(200, stream=PacedBytes((), drop=True)), _reject(503, "service_unavailable")])
    request = replace(_REQUEST, overrides=replace(_REQUEST.overrides, wait_for_connectivity=True))

    with pytest.raises(ProviderError) as failed:
        await run_loop(spec(_provider(paths)), list(_REQUEST.messages), request_template=request)

    assert failed.value.status_code == 503
    assert traffic.order == ["usage", "api.openai.com", "usage", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [402, 429])
async def test_reconnect_reissues_the_current_paid_alias_without_rewinding_or_advancing(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    _reconnect_on_drop(monkeypatch)
    provider = _provider(paths, Config.model_validate({"models": _ordered_models()}))
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))
    traffic.replies.extend([_reject(402), httpx.Response(200, stream=PacedBytes((), drop=True)), _reject(status)])
    request = replace(_REQUEST, overrides=replace(_REQUEST.overrides, wait_for_connectivity=True))

    with pytest.raises(ProviderError) as failed:
        await run_loop(spec(provider), list(_REQUEST.messages), request_template=request)

    assert failed.value.status_code == status
    assert traffic.order == ["usage", "openrouter.ai", "api.openai.com", "usage", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("reissue", ["output_limit", "optional_tail"])
async def test_second_paid_alias_corrective_reissue(paths: RuntimePaths, traffic: _Traffic, reissue: str) -> None:
    provider = _provider(paths, Config.model_validate({"models": _ordered_models()}))
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))

    async def optional_input(_state: LoopState) -> Message:
        return Message(role="user", content="Optional tail")

    if reissue == "output_limit":
        traffic.replies.extend([_reject(402), _output_limit_response()])
        hooks = LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output)
    else:
        traffic.replies.extend([_reject(402), _reject(400, "context_length_exceeded")])
        hooks = LoopHooks(optional_input=optional_input)

    messages = list(_REQUEST.messages)
    _, record = await run_loop(spec(provider), messages, hooks=hooks)

    assert record.content == "Answered"
    assert messages[-1].meta.fallback_model == "direct"
    assert traffic.order == ["usage", "openrouter.ai", "api.openai.com", "usage", "api.openai.com"]
    if reissue == "optional_tail":
        assert b"Optional tail" in traffic.sends[-2].content
        assert b"Optional tail" not in traffic.sends[-1].content


@pytest.mark.asyncio
async def test_a_missing_paid_cursor_does_not_rewind(paths: RuntimePaths, traffic: _Traffic) -> None:
    request = replace(_REQUEST, paid_overflow_history=PaidOverflowHistory(paid_alias="absent"))

    with pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(_provider(paths), request)

    assert traffic.order == ["usage"]


@pytest.mark.asyncio
async def test_direct_work_blocks_openrouter_on_output_limit_reissue(paths: RuntimePaths, traffic: _Traffic) -> None:
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))
    traffic.replies.extend([_output_limit_response(), _reject(429, "insufficient_quota")])
    record = run_record()

    with pytest.raises(ProviderError) as failed:
        await run_loop(
            spec(_provider(paths)),
            list(_REQUEST.messages),
            hooks=LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output),
            record=record,
        )

    assert failed.value.code == QUOTA_EXHAUSTED
    assert record.metrics is not None
    assert record.metrics.tokens.total_tokens > 0
    assert traffic.order == ["usage", "api.openai.com", "usage", "api.openai.com"]


@pytest.mark.asyncio
async def test_tool_followup_can_overflow_without_replaying_codex_state(paths: RuntimePaths, traffic: _Traffic) -> None:
    traffic.usage.insert(0, httpx.Response(200, json=_PAYLOAD))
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
    provider = _provider(paths)
    messages = list(_REQUEST.messages)
    await run_loop(spec(provider, toolkit(echo)), messages)

    first = next(message for message in messages if message.tool_calls)
    assert "codex-only" in json.dumps(first.provider_data)
    assert messages[-1].meta.fallback_model == "direct"
    assert traffic.order == ["usage", "chatgpt.com", "usage", "api.openai.com"]
    body = json.loads(traffic.sends[-1].content)
    assert "codex-only" not in json.dumps(body)
    assert "previous_response_id" not in body
    assert any(item.get("type") == "function_call_output" and item["output"] == "sunny" for item in body["input"])
