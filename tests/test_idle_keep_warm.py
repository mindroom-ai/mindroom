"""Keep-warm only refreshes a proven, sufficiently large cache on a pinned route."""

from __future__ import annotations

import os
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.budgets.pricing import model_prices
from mindroom.config.agent import AgentConfig, AgentPrivateConfig, TeamConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, PromptCacheKeepWarmConfig, resolve_prompt_cache_keep_warm
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.file_locks import touch_file_version
from mindroom.history.idle_policy import refresh_budget, supports_refresh
from mindroom.history.types import HistoryScope
from mindroom.history.warm_frames import (
    _clear_fork_frames,
    complete_warm_answer,
    lookup_warm_lease,
    remember_answer_frame,
    session_warm_touch,
    warm_activity_window,
    warm_frame_key,
)
from mindroom.hooks.registry import HookRegistry, HookRegistryLifetime, HookRegistryState
from mindroom.judgment.cold_cache import idle_seconds_before_turn
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.messages import Message
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
)
from mindroom.llm.provider import ModelRequest, RequestOverrides, StreamTracker, ToolSpec, TurnCompleted, complete
from mindroom.llm.request_identity import v2_digest
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.model_defaults import ANTHROPIC_BASE_URL_DEFAULT, ANTHROPIC_OPENROUTER_BASE_URL
from mindroom.providers.identity import model_identity, session_warm_key
from mindroom.providers.openai.build import build_provider
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.fakes.scripted_model import usage
from tests.providers.anthropic_family_support import claude_message, route_provider, sse_reply
from tests.providers.golden_support import Wire, hide_provider_environment, pipeline_provider
from tests.providers.openai_family_support import provider_runtime
from tests.runtime_fixture_helpers import test_runtime_paths

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.history.warm_frames import WarmFrameKey
    from mindroom.llm.prompt_cache import SessionWarmKey
    from mindroom.llm.provider import PromptCacheTtl


@pytest.fixture(autouse=True)
def _isolated_frames() -> Iterator[None]:
    _clear_fork_frames()
    yield
    _clear_fork_frames()


def test_inherited_limits_and_cost_cap() -> None:
    """Agent and team overrides inherit unspecified fields, including disabling keep-warm globally."""
    config = Config(
        defaults={"prompt_cache_keep_warm": {"enabled": False, "min_tokens": 100, "max_pings": 1}},
        agents={"agent": AgentConfig(display_name="Agent", role="Help", prompt_cache_keep_warm={"max_pings": 5})},
        teams={
            "team": TeamConfig(
                display_name="Team",
                role="Help",
                agents=["agent"],
                prompt_cache_keep_warm={"enabled": True},
            ),
        },
    )
    assert resolve_prompt_cache_keep_warm(config, "agent") == PromptCacheKeepWarmConfig(
        enabled=False,
        min_tokens=100,
        max_pings=5,
    )
    team = resolve_prompt_cache_keep_warm(config, "team")
    assert team == PromptCacheKeepWarmConfig(enabled=True, min_tokens=100, max_pings=1)
    model = ModelConfig(
        provider="anthropic",
        id="claude-sonnet-5-5",
        pricing={"input": 5, "output": 25, "cache_write": 8, "cache_read": 1},
    )
    config.models["priced"] = model
    answer = Message(role="assistant", metrics=usage(0, 1, cache_read_tokens=100_000))
    priced = model_prices(config)[("Anthropic", model.id)]
    budget = refresh_budget(answer, model, priced)
    assert budget is not None
    assert float(budget.allowance) == 0.35
    assert float(budget.expected_cost) == 0.1
    assert refresh_budget(answer, model, None) is None
    assert not supports_refresh(FIXED_5M_PROMPT_CACHE)
    assert not supports_refresh(ELASTIC_PROMPT_CACHE)


@pytest.mark.parametrize(("read", "write"), [(2, 1), (2, 2), (0, 0), (1, None), (None, 8)])
def test_keep_warm_requires_explicit_write_savings(read: int | None, write: int | None) -> None:
    """Rates inferred from uncached input cannot authorize speculative spend."""
    model = ModelConfig(
        provider="anthropic",
        id="claude-sonnet-5-5",
        pricing={"input": 5, "output": 25, "cache_read": read, "cache_write": write},
    )
    priced = model_prices(Config(models={"priced": model}))[("Anthropic", model.id)]
    answer = Message(role="assistant", metrics=usage(0, 1, cache_read_tokens=100_000))
    assert refresh_budget(answer, model, priced) is None


def _session_key(paths: RuntimePaths, session: str = "thread") -> SessionWarmKey:
    model = ModelConfig(provider="anthropic", id="claude-sonnet-5-5")
    key = session_warm_key(paths.storage_root, "agent", session, model, model_name="default", runtime_paths=paths)
    assert key is not None
    return key


@pytest.fixture
def warm_owner() -> HookRegistryLifetime:
    """A live lifetime for unit tests that seed a confirmed refresh."""
    return HookRegistryState(HookRegistry.empty()).lifetime()


def _confirm_test_refresh(
    owner: HookRegistryLifetime,
    answer: Message,
    key: SessionWarmKey,
    start: float,
    end: float,
) -> WarmFrameKey:
    frame = warm_frame_key(key[0], HistoryScope("agent", key[1]), key[2])
    run = RunRecord(run_id="run", status=RunStatus.completed, messages=[answer])
    remember_answer_frame(frame, run.run_id, ModelRequest(messages=()), answer, owner, key[-1])
    complete_warm_answer(frame, run)
    lease = lookup_warm_lease(frame, answer)
    assert lease is not None
    lease.touch = start, end
    lease.session_hint = key
    return frame


def _answer(n: object = "prefix") -> Message:
    return Message(
        role="assistant",
        created_at=100,
        meta=MessageMeta(request_identity=v2_digest(n), cache_routing=v2_digest("route")),
    )


def test_refresh_window_is_scoped_to_the_completed_answer(tmp_path: Path, warm_owner: HookRegistryLifetime) -> None:
    """Matching prefix text alone does not transfer a confirmed refresh."""
    paths = test_runtime_paths(tmp_path)
    answer = _answer()
    hint = _session_key(paths)
    key = _confirm_test_refresh(warm_owner, answer, hint, 3280, 3282)
    assert warm_activity_window(key, answer, credential_version=hint[-1]) == (3280, 3282)
    get_runtime_shared_credentials_manager(paths).save_credentials("anthropic", {"api_key": "test-rotated"})
    assert warm_activity_window(key, answer, credential_version=_session_key(paths)[-1]) == (100, 100)
    assert warm_activity_window(key, _answer(), credential_version=hint[-1]) == (100, 100)
    assert warm_activity_window((tmp_path / "other", *key[1:]), answer, credential_version=hint[-1]) == (100, 100)
    assert warm_activity_window(
        key,
        replace(answer, meta=replace(answer.meta, cache_routing="other")),
        credential_version=hint[-1],
    ) == (100, 100)
    assert answer.created_at == 100


def test_eviction_discards_both_exact_and_early_warmth(tmp_path: Path, warm_owner: HookRegistryLifetime) -> None:
    """Both lookup paths are views of the same bounded lease."""
    paths = test_runtime_paths(tmp_path)
    answer = _answer(0)
    key = _confirm_test_refresh(warm_owner, answer, _session_key(paths, "0"), 3280, 3282)
    for i in range(1, 257):
        _confirm_test_refresh(warm_owner, _answer(i), _session_key(paths, str(i)), 3280, 3282)
    assert warm_activity_window(key, answer, credential_version=_session_key(paths)[-1]) == (100, 100)
    assert session_warm_touch(_session_key(paths, "0")) is None
    assert session_warm_touch(_session_key(paths, "256")) == 3282


@pytest.mark.parametrize(("touch", "idle"), [(0, 90), (10, 90), (85, 15), (101, 90)])
def test_cold_cache_idle_uses_only_a_newer_non_future_touch(
    tmp_path: Path,
    touch: int,
    idle: int,
    warm_owner: HookRegistryLifetime,
) -> None:
    """Cheap-model selection and planning see keep-warm before opening the stored session."""
    session_key = _session_key(test_runtime_paths(tmp_path))
    hint = session_key
    assert hint is not None
    _confirm_test_refresh(warm_owner, _answer(), hint, touch, touch)
    reply = ResolvedVisibleMessage(
        "@agent:example.org",
        "reply",
        5000,
        "$x",
        {},
        "$thread",
        "$edit",
        edited_timestamp=10000,
    )
    assert (
        idle_seconds_before_turn(
            [reply],
            agent_user_id=reply.sender,
            source_event_ids=(),
            now=100,
            session_key=session_key,
        )
        == idle
    )
    assert (
        idle_seconds_before_turn([], agent_user_id=reply.sender, source_event_ids=(), now=100, session_key=session_key)
        is None
    )


def test_guarded_sidecar_touch_never_marks_replacement(tmp_path: Path) -> None:
    """Touch an unchanged sidecar, but never one replaced while the ping was in flight."""
    path = tmp_path / "sidecar.json"
    path.write_text("original")
    os.utime(path, (100, 100))
    version = path.stat()
    touch_file_version(path, version, now=200)
    assert path.stat().st_mtime == 200
    touch_file_version(path, version, now=210)  # Same inode, but a newer mtime.
    assert path.stat().st_mtime == 200
    successor = tmp_path / "successor"
    successor.write_text("next")
    os.utime(successor, ns=(version.st_atime_ns, version.st_mtime_ns))
    successor.replace(path)
    touch_file_version(path, version, now=230)
    assert path.stat().st_mtime_ns == version.st_mtime_ns
    assert path.read_text() == "next"


@pytest.mark.parametrize("beta", [False, True])
@pytest.mark.parametrize("ttl", [None, "5m"])
@pytest.mark.asyncio
async def test_claude_prewarm_sends_zero_nonstreaming_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ttl: PromptCacheTtl | None,
    *,
    beta: bool,
) -> None:
    """The final SDK body keeps thinking, tools and cache markers, over raw limits and stream overrides."""
    hide_provider_environment(monkeypatch)
    counts = {
        "input_tokens": 5,
        "output_tokens": 0,
        "cache_read_input_tokens": 60_000,
        "cache_creation_input_tokens": 0,
    }
    wire = Wire(httpx.Response(200, json=claude_message([], stop_reason="max_tokens", usage=counts)))
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="anthropic/claude-sonnet-5-5" if beta else "claude-sonnet-5-5",
        extra_kwargs={
            "base_url": ANTHROPIC_OPENROUTER_BASE_URL if beta else None,
            "thinking": {"type": "adaptive"},
            "request_params": {
                "max_tokens": 998,
                "extra_body": {
                    "max_tokens": 999,
                    "stream": True,
                    **({"provider": {"only": ["anthropic"]}} if beta else {}),
                },
            },
        },
    )
    assert provider.capabilities.prompt_cache_prewarm
    request = ModelRequest(
        messages=(Message(role="system", content="System"), Message(role="user", content="Task")),
        tools=(
            ToolSpec(
                name="lookup",
                description="Look up a test record",
                strict=beta,
                parameters={"type": "object", "properties": {"cache_control": {"type": "string"}}},
            ),
        ),
    )
    prewarm = replace(request, prewarm=True, overrides=replace(request.overrides, prompt_cache_ttl=ttl))
    assert provider.context_key(prewarm) == provider.context_key(request)
    with capture_logs() as logs:
        events = [event async for event in provider.stream(prewarm)]
    assert len(wire.requests) == 1
    assert isinstance(completed := events[-1], TurnCompleted)
    assert (completed.stop_reason, completed.message.metrics.tokens.cache_read_tokens) == ("output_limit", 60_000)
    assert not any(log["event"] == "claude_output_limit_reached" for log in logs)
    body = wire.body()
    if beta:
        assert body["provider"] == {"only": ["anthropic"]}
    assert (body["max_tokens"], body["stream"], body["thinking"]["type"]) == (0, False, "adaptive")
    assert body["tools"][0]["name"] == "lookup"
    assert body["system"][0]["cache_control"] == {"type": "ephemeral", **({"ttl": "1h"} if ttl is None else {})}


@pytest.mark.parametrize(
    ("route", "kwargs"),
    [
        ("bedrock_claude", {}),
        ("vertexai_claude", {}),
        ("anthropic", {"cache_system_prompt": False}),
        ("anthropic", {"thinking": {"type": "enabled", "budget_tokens": 2048}}),
        ("anthropic", {"request_params": {"extra_body": {"cache_control": {"type": "ephemeral", "ttl": "1h"}}}}),
        ("anthropic", {"request_params": {"messages": []}}),
        ("anthropic", {"base_url": "https://proxy.example.org"}),
    ],
)
def test_claude_prewarm_is_a_narrow_capability(tmp_path: Path, route: str, kwargs: dict[str, object]) -> None:
    """Manual thinking, authored wires, and unverified endpoints never get a ping."""
    assert not route_provider(route, tmp_path, Wire(), extra_kwargs=kwargs).capabilities.prompt_cache_prewarm


@pytest.mark.parametrize("finish_reason", ["length", "error", "list-content"])
@pytest.mark.parametrize("ttl", [None, "5m"])
@pytest.mark.asyncio
async def test_openrouter_prewarm_parses_nonstreaming_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
    ttl: PromptCacheTtl | None,
) -> None:
    """Preserve provider prefs and reasoning; a zero-limit finish is not a warning, an error still is."""
    hide_provider_environment(monkeypatch)
    model = "anthropic/claude-sonnet-5.5"
    content = [{"type": "text", "text": "Unexpected"}] if finish_reason == "list-content" else None
    wire = Wire(
        httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "model": model,
                "object": "chat.completion",
                "provider": "Anthropic",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "length" if finish_reason == "list-content" else finish_reason,
                        "message": {"role": "assistant", "content": content},
                    },
                ],
                "usage": {
                    "prompt_tokens": 60005,
                    "completion_tokens": 0,
                    "total_tokens": 60005,
                    "prompt_tokens_details": {"cached_tokens": 60000, "cache_write_tokens": 0},
                },
            },
        ),
    )
    extra = {
        "max_tokens": 123,
        "max_completion_tokens": 456,
        "stream_options": {"include_usage": True},
        "stream": True,
        "provider": {"only": ["anthropic"], "order": ["Anthropic"]},
        "reasoning": {"effort": "medium"},
    }
    provider = build_provider(
        ModelConfig(
            provider="openrouter",
            id=model,
            api_key="test-key",
            extra_kwargs={
                "request_params": {"max_completion_tokens": 789, "extra_body": extra},
            },
        ),
        provider_runtime(test_runtime_paths(tmp_path), http_client=wire.client),
    )
    assert provider.capabilities.prompt_cache_prewarm
    request = ModelRequest(messages=(Message(role="system", content="System"), Message(role="user", content="Task")))
    prewarm = replace(request, prewarm=True, overrides=replace(request.overrides, prompt_cache_ttl=ttl))
    assert provider.context_key(prewarm) == provider.context_key(request)
    adapter = provider
    provider = WrappedProvider(
        pipeline_provider(adapter) if finish_reason == "length" else adapter,
        partial(
            fallback_stream,
            model_name="primary",
            cooldown_key="primary",
            chain=[
                ChainModel("fallback", None, lambda: adapter, "fallback"),
            ],
        ),
    )
    with capture_logs() as logs:
        if finish_reason != "length":
            tracker = StreamTracker(provider.identity)
            with pytest.raises(ProviderError, match="finish_reason=error"):
                await complete(provider, prewarm, tracker=tracker)
            usage = tracker.reported.received
            assert usage is not None
            assert usage.tokens.cache_read_tokens == 60_000
        else:
            events = [event async for event in provider.stream(prewarm)]
            assert isinstance(completed := events[-1], TurnCompleted)
            assert (completed.stop_reason, completed.message.metrics.tokens.cache_read_tokens) == (
                "output_limit",
                60_000,
            )
    assert any(log["event"] == "chat_abnormal_finish" for log in logs) == (finish_reason != "length")
    if finish_reason == "length":
        assert any(log["event"] == "LLM usage" and log.get("served_provider") == "Anthropic" for log in logs)
    assert len(wire.requests) == 1
    body = wire.body()
    assert (body["max_tokens"], body["stream"]) == (0, False)
    assert "stream_options" not in body
    assert "max_completion_tokens" not in body
    assert body["provider"] == extra["provider"]
    assert body["reasoning"] == extra["reasoning"]
    assert body["messages"][0]["content"][0]["cache_control"] == {
        "type": "ephemeral",
        **({"ttl": "1h"} if ttl is None else {}),
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {"api": "responses"},
        {"id": "openrouter/auto"},
        {"id": "anthropic/claude-sonnet-5.5@preset/demo"},
        {"id": "deepseek/deepseek-v4-pro"},
        {"extra_kwargs": {"models": ["anthropic/claude-opus-5.5"]}},
        *(
            {"extra_kwargs": {"request_params": {"extra_body": {key: None}}}}
            for key in ("model", "fallbacks", "route", "preset", "messages")
        ),
    ],
)
def test_openrouter_prewarm_excludes_unpinned_models_and_responses(tmp_path: Path, overrides: dict[str, Any]) -> None:
    """A configured model name alone is not proof that OpenRouter will send to it."""
    extra = overrides.get("extra_kwargs", {})
    params = extra.get("request_params", {})
    body = {"provider": {"only": ["anthropic"]}, **params.get("extra_body", {})}
    model = ModelConfig.model_validate(
        {
            "provider": "openrouter",
            "id": "anthropic/claude-sonnet-5.5",
            "api_key": "test-key",
            **overrides,
            "extra_kwargs": {**extra, "request_params": {**params, "extra_body": body}},
        },
    )
    assert not build_provider(model, provider_runtime(test_runtime_paths(tmp_path))).capabilities.prompt_cache_prewarm


def test_session_warmth_cannot_cross_model_or_private_requester(
    tmp_path: Path,
    warm_owner: HookRegistryLifetime,
) -> None:
    """Pre-SQLite hints use the actual store root and provider/model, even for the same Matrix thread."""
    models = {
        "default": ModelConfig(provider="anthropic", id="claude-sonnet-5-5"),
        "opus": ModelConfig(provider="anthropic", id="claude-opus-5-5"),
        "gateway": ModelConfig(provider="openrouter", id="claude-sonnet-5-5"),
        "messages_gateway": ModelConfig(
            provider="anthropic",
            id="claude-sonnet-5-5",
            extra_kwargs={"base_url": ANTHROPIC_OPENROUTER_BASE_URL},
        ),
    }
    config = Config(
        agents={"agent": AgentConfig(display_name="Agent", private=AgentPrivateConfig(per="user", root="data"))},
        models=models,
    )
    paths = test_runtime_paths(tmp_path)

    def key(requester: str, model: str) -> SessionWarmKey | None:
        identity = ToolExecutionIdentity(
            channel="matrix",
            agent_name="agent",
            requester_id=requester,
            room_id="!room:example.org",
            thread_id="$thread",
            resolved_thread_id="$thread",
            session_id="thread",
        )
        storage = resolve_agent_storage("agent", config, paths, identity)
        return session_warm_key(
            storage.session_state_root,
            "agent",
            "thread",
            models[model],
            model_name=model,
            runtime_paths=paths,
        )

    alice = key("@alice:example.org", "default")
    hint = alice
    assert hint is not None
    _confirm_test_refresh(warm_owner, _answer(), hint, 90, 91)
    reply = ResolvedVisibleMessage("@agent:example.org", "reply", 1000, "$x", {}, "$thread", "$x")

    def idle(session: SessionWarmKey | None) -> float | None:
        return idle_seconds_before_turn(
            [reply],
            agent_user_id=reply.sender,
            source_event_ids=(),
            now=100,
            session_key=session,
        )

    assert idle(alice) == 9
    assert idle(key("@bob:example.org", "default")) == 99
    assert idle(key("@alice:example.org", "opus")) == 99
    assert idle(key("@alice:example.org", "gateway")) == 99
    assert model_identity(models["default"]) == model_identity(models["messages_gateway"])
    assert idle(key("@alice:example.org", "messages_gateway")) == 99
    models["other"] = models["default"].model_copy()
    assert idle(key("@alice:example.org", "other")) == 99
    get_runtime_shared_credentials_manager(paths).save_credentials("ANTHROPIC_API_KEY", {"api_key": "test-rotated"})
    assert idle(key("@alice:example.org", "default")) == 99
    models["default"].api_key = "test-account-b"
    assert key("@alice:example.org", "default") is None
    models["default"].api_key = None
    models["default"].extra_kwargs = {"request_params": {"extra_headers": {"x-workspace": "alternate"}}}
    assert idle(key("@alice:example.org", "default")) == 99


def test_session_warmth_survives_nondestination_model_reload(tmp_path: Path, warm_owner: HookRegistryLifetime) -> None:
    """Display and accounting edits keep the route's hint; moving the same model to a gateway drops it."""
    paths = test_runtime_paths(tmp_path)
    model = ModelConfig(provider="anthropic", id="claude-sonnet-5-5")

    def key(config: ModelConfig) -> SessionWarmKey | None:
        return session_warm_key(
            paths.storage_root,
            "agent",
            "thread",
            config,
            model_name="default",
            runtime_paths=paths,
        )

    hint = key(model)
    assert hint is not None
    _confirm_test_refresh(warm_owner, _answer(), hint, 90, 91)
    updated = model.model_copy(
        update={
            "display_name": "Renamed Claude",
            "icon": "claude.png",
            "context_window": 100_000,
            "pricing": ModelPricing(input=5, output=25, cache_write=8, cache_read=1),
            "fallbacks": ["cheap"],
        },
    )
    assert session_warm_touch(key(updated)) == 91
    gateway = updated.model_copy(update={"extra_kwargs": {"base_url": ANTHROPIC_OPENROUTER_BASE_URL}})
    assert session_warm_touch(key(gateway)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "openrouter"], ids=["messages", "chat"])
@pytest.mark.parametrize(
    "provider",
    [None, {"order": ["anthropic"]}, {"only": ["anthropic", "amazon-bedrock"]}, {"only": ["amazon-bedrock"]}],
    ids=["missing", "order-only", "multiple", "other"],
)
async def test_openrouter_prewarm_requires_anthropic_to_be_the_only_effective_upstream(
    tmp_path: Path,
    route: str,
    provider: dict[str, list[str]] | None,
) -> None:
    """A raw SDK body override can replace the pin; an ineligible request never reaches the wire."""
    wire = Wire()
    params = {"provider": {"only": ["anthropic"]}, "extra_body": {"provider": provider}} if provider else {}
    model_id = "anthropic/claude-sonnet-5.5"
    if route == "anthropic":
        adapter = route_provider(
            "anthropic",
            tmp_path,
            wire,
            id=model_id,
            extra_kwargs={"base_url": ANTHROPIC_OPENROUTER_BASE_URL, "request_params": params},
        )
    else:
        adapter = build_provider(
            ModelConfig(provider=route, id=model_id, api_key="test-key", extra_kwargs={"request_params": params}),
            provider_runtime(test_runtime_paths(tmp_path), http_client=wire.client),
        )
    assert not adapter.capabilities.prompt_cache_prewarm
    request = ModelRequest(messages=(Message(role="user", content="Task"),), prewarm=True)
    with pytest.raises(WarmCacheUnavailableError, match="prewarm_unsupported"):
        _ = [event async for event in adapter.stream(request)]
    assert not wire.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("body_override", [False, True])
async def test_openrouter_messages_does_not_prewarm_non_claude_models(tmp_path: Path, *, body_override: bool) -> None:
    """The Anthropic-compatible gateway wire alone is not a promise of Claude's zero-output contract."""
    wire = Wire()
    gemini = "google/gemini-3.5-flash"
    adapter = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="anthropic/claude-sonnet-5-5" if body_override else gemini,
        extra_kwargs={
            "base_url": ANTHROPIC_OPENROUTER_BASE_URL,
            "request_params": {
                "extra_body": {"provider": {"only": ["anthropic"]}, **({"model": gemini} if body_override else {})},
            },
        },
    )
    assert not adapter.capabilities.prompt_cache_prewarm
    request = ModelRequest(messages=(Message(role="user", content="Task"),), prewarm=True)
    with pytest.raises(WarmCacheUnavailableError, match="prewarm_unsupported"):
        _ = [event async for event in adapter.stream(request)]
    assert not wire.requests


@pytest.mark.parametrize("override", [None, "base_url", "client_params"])
def test_session_warmth_tracks_the_endpoint_file(
    tmp_path: Path,
    override: str | None,
    warm_owner: HookRegistryLifetime,
) -> None:
    """Rotating an env-backed endpoint invalidates its hint except when an authored URL wins."""
    paths = replace(test_runtime_paths(tmp_path), process_env={"ANTHROPIC_BASE_URL_FILE": "endpoint"})
    endpoint_file = tmp_path / "endpoint"
    extra = {"base_url": ANTHROPIC_BASE_URL_DEFAULT}
    if override == "client_params":
        extra = {"client_params": extra}
    model = ModelConfig(provider="anthropic", id="claude-sonnet-5-5", extra_kwargs=extra if override else None)

    endpoint_file.write_text(ANTHROPIC_BASE_URL_DEFAULT + "\n", encoding="utf-8")
    original = session_warm_key(paths.storage_root, "agent", "thread", model, model_name="default", runtime_paths=paths)
    endpoint_file.write_text(ANTHROPIC_OPENROUTER_BASE_URL + "\n", encoding="utf-8")
    current = session_warm_key(paths.storage_root, "agent", "thread", model, model_name="default", runtime_paths=paths)
    # A ping using the previously built adapter must still record against the old endpoint.
    built = session_warm_key(
        paths.storage_root,
        "agent",
        "thread",
        model,
        model_name="default",
        runtime_paths=paths,
        built_endpoint=ANTHROPIC_BASE_URL_DEFAULT,
    )
    hint = built
    assert hint is not None
    _confirm_test_refresh(warm_owner, _answer(), hint, 90, 91)
    assert built == original
    assert (current == original) == bool(override)
    assert session_warm_touch(original) == 91
    assert session_warm_touch(current) == (91 if override else None)


@pytest.mark.parametrize("field", ["cache_control", "system", "messages", "message-level", "tools"])
@pytest.mark.parametrize("prewarm", [False, True])
@pytest.mark.asyncio
async def test_only_claude_prewarm_rejects_authored_cache_markers(
    tmp_path: Path,
    field: str,
    *,
    prewarm: bool,
) -> None:
    """Authored wire markers prevent cache-only pings, not warm idle compaction requests."""
    marker = {"cache_control": {"type": "ephemeral"}}
    inline = {
        **marker,
        "system": [{"type": "text", "text": "test", **marker}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "test", **marker}]}],
        "message-level": [{"role": "user", "content": "test", **marker}],
        "tools": [{"name": "lookup", "input_schema": {"type": "object"}, **marker}],
    }
    wire_field = "messages" if field == "message-level" else field
    wire = Wire(sse_reply([{"type": "text", "text": "Summary"}]))
    adapter = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={"request_params": {"extra_body": {wire_field: inline[field]}}},
    )
    assert not adapter.capabilities.prompt_cache_prewarm
    request = ModelRequest(
        messages=(Message(role="user", content="Task"),),
        prewarm=prewarm,
        overrides=RequestOverrides(warm_cache_only=not prewarm),
    )
    if prewarm:
        with pytest.raises(WarmCacheUnavailableError, match="authored_cache_markers"):
            _ = [event async for event in adapter.stream(request)]
        assert not wire.requests
    else:
        events = [event async for event in adapter.stream(request)]
        assert isinstance(events[-1], TurnCompleted)
        assert wire.body()[wire_field] == inline[field]


def test_claude_tool_schema_property_is_not_an_authored_marker(tmp_path: Path) -> None:
    """An authored tools override can describe a parameter named cache_control without setting a marker."""
    tool = {"name": "lookup", "input_schema": {"type": "object", "properties": {"cache_control": {"type": "string"}}}}
    adapter = route_provider(
        "anthropic",
        tmp_path,
        Wire(),
        extra_kwargs={"request_params": {"extra_body": {"tools": [tool]}}},
    )
    assert adapter.capabilities.prompt_cache_prewarm
