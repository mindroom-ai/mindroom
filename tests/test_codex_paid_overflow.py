"""Verify paid overflow through the guarded registry pipeline without real provider calls."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import httpx
import pytest

from mindroom.agent_loop.model_loop import ContinueText, LoopHooks, LoopState
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.config.main import Config
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.history.summary_fork import compaction_fork_request
from mindroom.llm.errors import CODEX_INCLUDED_USAGE_BLOCKED, QUOTA_EXHAUSTED, ProviderError
from mindroom.llm.messages import Message
from mindroom.llm.provider import complete
from mindroom.providers import registry
from mindroom.providers.pipeline import connectivity, retry
from mindroom.tool_system.worker_routing import build_requester_execution_identity
from tests.agent_loop.helpers import echo, run_loop, run_record, spec, toolkit
from tests.providers.golden_support import PacedBytes, encoded_response
from tests.providers.test_openai_family_wire import (
    _FUNCTION_CALL,
    _REASONING_ITEM,
    _SERVER_ERROR,
    _argument_delta,
    _completed,
    _item_event,
    _response,
    _responses_reply,
    _text_events,
)
from tests.test_codex_allowance_guard import _DENIED, _EXTRA, _EXTRA_LIMIT, _PAYLOAD, _login
from tests.test_codex_allowance_guard import traffic as traffic  # noqa: PLC0414 - share the transport fixture
from tests.test_codex_user_auth import _ALICE, _REQUEST, _encrypted_paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.provider import ModelProvider, TurnCompleted
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from tests.test_codex_allowance_guard import _Traffic

_PAID = {"openai": "direct", "openrouter": "broker"}
_EXHAUSTED = _PAYLOAD | {"rate_limit": _DENIED, "rate_limit_reached_type": {"type": "rate_limit_reached"}}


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


def _provider(paths: RuntimePaths) -> ModelProvider:
    return registry.build_model_provider(
        Config.model_validate({"models": _models()}),
        paths,
        execution_identity=_identity(paths),
    )


@pytest.mark.parametrize(
    ("name", "patch"),
    [
        ("default", {"provider": "openai", "extra_kwargs": {"paid_overflow": _PAID}}),
        ("default", {"extra_kwargs": _EXTRA | {"require_included_usage": False, "paid_overflow": _PAID}}),
        *(
            ("default", {"extra_kwargs": _EXTRA | {"paid_overflow": _PAID | patch}})
            for patch in (
                {"openai": "missing"},
                {"openai": "default"},
                {"openrouter": "direct"},
                {"openai": "direct@high"},
                {"skip": True},
            )
        ),
        ("direct", {"id": "other"}),
        ("direct", {"host": "https://example.org"}),
        ("direct", {"fallbacks": ["broker"]}),
        ("direct", {"extra_kwargs": {"paid_overflow": _PAID}}),
        ("direct", {"extra_kwargs": {"client_params": {"base_url": "https://api.openai.com.example.org/v1"}}}),
        *(
            pytest.param(name, {"extra_kwargs": extra | override}, id=f"{name}-model-override-{layer}")
            for name, extra in (("default", _EXTRA | {"paid_overflow": _PAID}), ("direct", {}))
            for layer, override in (
                ("params", {"request_params": {"model": "other"}}),
                ("body", {"extra_body": {"model": "other"}}),
                ("params-body", {"request_params": {"extra_body": {"model": "other"}}}),
            )
        ),
        ("broker", {"id": "other/gpt-5.6-sol"}),
        ("broker", {"extra_kwargs": {"request_params": {"route": "fallback"}}}),
    ],
)
def test_invalid_overflow_config(name: str, patch: dict[str, object]) -> None:
    models = _models()
    models[name].update(patch)
    with pytest.raises(ValueError, match="paid_overflow"):
        Config.model_validate({"models": models})


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_overflow_starts_with_the_selected_subscription(tmp_path: Path, traffic: _Traffic, allowed: bool) -> None:
    paths = _encrypted_paths(tmp_path)
    _login(paths, "work")
    config = Config.model_validate({"models": _models()})
    provider = registry.build_model_provider(config, paths, execution_identity=_identity(paths))
    traffic.paid = True
    traffic.usage.extend(
        [httpx.Response(200, json=_PAYLOAD if allowed else _EXHAUSTED), httpx.Response(200, json=_PAYLOAD)],
    )
    turn = await complete(provider, _REQUEST)
    assert turn.message.meta.fallback_model == (None if allowed else "direct")
    assert (await complete(provider, _REQUEST)).message.meta.fallback_model is None
    assert traffic.order == ["usage", "chatgpt.com" if allowed else "api.openai.com", "usage", "chatgpt.com"]
    assert all("paid_overflow" not in json.loads(req.content) for req in traffic.sends)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "patch",
    [
        {"rate_limit": _PAYLOAD["rate_limit"], "additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": _DENIED}]},
        {"additional_rate_limits": [_EXTRA_LIMIT | {"rate_limit": {}}]},
        {"spend_control": {"reached": True}},
        {"spend_control": {"reached": 0}},
        {"rate_limit_reached_type": {"type": "spend_limit_reached"}},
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
    provider = registry.build_model_provider(
        Config.model_validate({"models": models}),
        paths,
        execution_identity=_identity(paths),
    )
    traffic.paid = True
    if isinstance(patch, dict):
        traffic.usage.append(httpx.Response(200, json=_EXHAUSTED | patch))
    elif patch == "stall":
        traffic.usage.append(asyncio.Event())
    else:
        assert isinstance(patch, int)
        traffic.usage.extend(httpx.Response(patch) for _ in range(2))
    with pytest.raises(ProviderError) as failed:
        await complete(provider, _REQUEST)
    assert (type(failed.value), failed.value.code) == (ProviderError, CODEX_INCLUDED_USAGE_BLOCKED)
    assert traffic.order == ["usage"] * (2 if patch == 503 else 1)


def _reject(status: int, code: str | None = None, *, error_type: str | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"message": "Rejected", "code": code, "type": error_type}},
        headers={"Retry-After": "0.001"},
    )


@pytest.fixture
def paths(tmp_path: Path, traffic: _Traffic) -> RuntimePaths:
    runtime = _encrypted_paths(tmp_path)
    _login(runtime, "work")
    traffic.paid = True
    traffic.usage.append(httpx.Response(200, json=_EXHAUSTED))
    return runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 402, 503])
async def test_openrouter_requires_an_explicit_uncommitted_openai_rejection(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    models = _models()
    for model in models.values():
        model["reasoning"] = {"levels": ["medium", "high"], "default": "medium"}
    config = Config.model_validate({"models": models})
    provider = registry.build_model_provider(config, paths, "default@high", execution_identity=_identity(paths))
    sends = 1 if status == 402 else 2
    traffic.replies.extend(_reject(status) for _ in range(sends))
    request = replace(_REQUEST, refused_routes={"direct:openai:gpt-5.6-sol:", "broker:openrouter:openai/gpt-5.6-sol:"})

    turn = await complete(provider, request)

    assert turn.message.meta.fallback_model == "broker@high"
    assert traffic.order == ["usage", *(["api.openai.com"] * sends), "openrouter.ai"]
    assert [json.loads(req.content)["reasoning"]["effort"] for req in traffic.sends] == ["high"] * (sends + 1)
    traffic.usage.append(httpx.Response(200, json=_PAYLOAD))
    assert (await complete(provider, request)).message.meta.fallback_model is None
    assert traffic.order[-2:] == ["usage", "chatgpt.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [408, 409, 504, 401, "UPSTREAM_TIMEOUT", "timeout_type", "unknown", "text", "reasoning", "hosted", "usage"],
)
async def test_ambiguous_or_committed_direct_failure_never_sends_to_openrouter(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    case: int | str,
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    monkeypatch.setattr(retry, "_retry_delay_seconds", lambda _: 0.0)
    provider = _provider(paths)
    if isinstance(case, int) or case in {"UPSTREAM_TIMEOUT", "timeout_type"}:
        status, code = (case, None) if isinstance(case, int) else (503, case)
        sends = 1 if status == 401 else 2
        traffic.replies.extend(
            (
                _reject(status, "server_error", error_type="vector_store_timeout")
                if case == "timeout_type"
                else _reject(status, code)
            )
            for _ in range(sends)
        )
    else:
        sends = 2 if case in {"unknown", "usage"} else 1
        reply = {
            "unknown": lambda: httpx.Response(200, stream=PacedBytes((), drop=True)),
            "text": lambda: encoded_response(_responses_reply(*_text_events("Started"), _SERVER_ERROR)),
            "reasoning": lambda: encoded_response(
                _responses_reply({"type": "response.reasoning_summary_text.delta", "delta": "Thinking"}, _SERVER_ERROR),
            ),
            "hosted": lambda: encoded_response(
                _responses_reply(
                    _item_event("added", {"type": "web_search_call", "id": "search", "status": "in_progress"}),
                    _SERVER_ERROR,
                ),
            ),
            "usage": lambda: encoded_response(
                _responses_reply(
                    {
                        "type": "response.failed",
                        "sequence_number": 1,
                        "response": _response("failed", error={"code": "server_error", "message": "Rejected"}),
                    },
                ),
            ),
        }[case]()
        traffic.replies.extend([reply, *([_reject(503)] if sends == 2 else [])])

    with pytest.raises(ProviderError) as failed:
        await complete(provider, _REQUEST)

    assert failed.value.provider == "OpenAI"
    assert traffic.order == ["usage", *(["api.openai.com"] * sends)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        pytest.param(
            [_item_event("added", _FUNCTION_CALL), _argument_delta('{"city"'), _SERVER_ERROR],
            id="partial-function-arguments",
        ),
        pytest.param([_item_event("done", _REASONING_ITEM), _SERVER_ERROR], id="buffered-reasoning"),
        pytest.param([_item_event("added", _REASONING_ITEM), _SERVER_ERROR], id="reasoning-started"),
        *(
            pytest.param([{"type": f"response.{kind}.delta", "delta": "Hidden"}, _SERVER_ERROR], id=kind)
            for kind in ("reasoning_text", "refusal")
        ),
        pytest.param(
            [{"type": "response.content_part.added", "part": {"type": "refusal", "refusal": ""}}, _SERVER_ERROR],
            id="refusal-content-part",
        ),
        pytest.param(
            [_item_event("added", {"type": "tool_search_call", "id": "ts_1", "status": "in_progress"}), _SERVER_ERROR],
            id="read-only-hosted-tool",
        ),
        *(
            pytest.param([_SERVER_ERROR | {"code": code, "message": "Upstream idle timeout exceeded"}], id=case)
            for code, case in [(None, "timeout-without-code"), ("server_error", "timeout-with-generic-code")]
        ),
    ],
)
async def test_a_direct_retry_does_not_clear_work_or_an_unknown_send(
    paths: RuntimePaths,
    traffic: _Traffic,
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
) -> None:
    monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 1)
    monkeypatch.setattr(retry, "_retry_delay_seconds", lambda _: 0.0)
    traffic.replies.extend([encoded_response(_responses_reply(*events)), _reject(503)])

    with pytest.raises(ProviderError) as failed:
        await complete(_provider(paths), _REQUEST)

    assert failed.value.status_code == 503
    assert traffic.order == ["usage", "api.openai.com", "api.openai.com"]


@pytest.mark.asyncio
@pytest.mark.parametrize("block", ["policy", "budget", "size", "effective_endpoint"])
async def test_unavailable_direct_route_is_never_skipped(paths: RuntimePaths, traffic: _Traffic, block: str) -> None:
    models = _models()
    options: dict[str, object] = {}
    if block == "policy":
        options["ai_policy"] = {"default": ["allowed"]}
        models["default"]["tags"] = models["broker"]["tags"] = ["allowed"]
    elif block == "budget":
        options["budgets"] = {"monthly_limit_usd": 0, "fallback_model": "direct"}
        models["direct"]["pricing"] = {"input": 1, "output": 1}
    elif block == "size":
        models["direct"]["context_window"] = 1
    else:
        paths = replace(paths, env_file_values={"OPENAI_BASE_URL": "https://api.openai.com@proxy.example.org/v1"})
        with pytest.raises(ValueError, match="paid_overflow targets must use the official"):
            validate_config_with_runtime({"models": models}, paths)
    provider = registry.build_model_provider(
        Config.model_validate({"models": models, **options}),
        paths,
        execution_identity=_identity(paths),
    )
    with pytest.raises(ProviderError, match="included usage is exhausted"):
        await complete(provider, _REQUEST)
    assert traffic.order == ["usage"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single", "composer", "compaction", "warm", "pinned", "on_demand"])
async def test_non_chat_pipelines_do_not_enable_paid_overflow(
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
    request = (
        compaction_fork_request(_REQUEST, warm_only=False)
        if mode == "compaction"
        else replace(
            _REQUEST,
            overrides=replace(_REQUEST.overrides, warm_cache_only=mode == "warm", allow_fallbacks=mode != "pinned"),
            compact_on_demand=mode == "on_demand",
        )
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
async def test_peer_mail_that_does_not_fit_preserves_paid_answer(paths: RuntimePaths, traffic: _Traffic) -> None:
    models = _models()
    models["direct"]["context_window"] = 4_000
    config = Config.model_validate({"models": models})
    provider = registry.build_model_provider(config, paths, execution_identity=_identity(paths))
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
        monkeypatch.setattr(retry, "_MAX_TRANSIENT_RETRIES", 0)
        probe = AsyncMock(side_effect=[False, True])
        monkeypatch.setattr(connectivity, "_probe_homeserver_reachable", probe)
        monkeypatch.setattr(connectivity, "_PROBE_BACKOFF_SECONDS", (0.0,))
        monkeypatch.setattr(connectivity, "_JITTER_RANGE_SECONDS", (0.0, 0.0))
        traffic.replies.append(httpx.Response(200, stream=PacedBytes((), drop=True)))
        operation = complete(
            provider,
            replace(_REQUEST, overrides=replace(_REQUEST.overrides, wait_for_connectivity=True)),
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
