"""Tests for cache-warm fork compaction."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any, Never
from uuid import uuid4

import httpx2
import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import LoopHooks
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.ai_policy import AIPolicyError
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.models import CompactionConfig, ModelConfig
from mindroom.constants import CLAUDE_CODE_PARKED_TTL_SECONDS
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.custom_tools.compact_context import CompactContextTools
from mindroom.history.compaction import compact_scope_history
from mindroom.history.idle_compaction import compact_idle_scope
from mindroom.history.mid_turn_compaction import mid_turn_compaction_hook
from mindroom.history.policy import _resolve_history_execution_plan
from mindroom.history.replay import _holds_fold_basis, configured_replay_plan, estimate_summary_text_tokens
from mindroom.history.request_messages import TurnMessages, build_request, scope_history_messages
from mindroom.history.request_size import RequestFrame, RequestSize, RequestSizer, request_sizer
from mindroom.history.runtime import compact_scope_now, prepare_scope_history, scope_fork_from_warm_frame
from mindroom.history.session_context import ScopeSessionContext
from mindroom.history.storage import new_scope_session, read_scope_state, set_force_compaction
from mindroom.history.summarizer import (
    ChunkState,
    Summarizer,
    SummaryModel,
    load_summarizer,
    summarize_chunk,
    summarize_runs,
)
from mindroom.history.summary_call import (
    CompactionForkToolCallError,
    CompactionSummaryIncompleteError,
    CompactionSummaryOutputLimitError,
    SummaryBudgetExceededError,
    _CompactionSummaryTimeoutError,
    request_compaction_summary,
)
from mindroom.history.summary_focus import format_compaction_focus
from mindroom.history.summary_fork import SummaryFork, build_scope_fork, prepare_fork_request
from mindroom.history.summary_message import compaction_summary_message, is_compaction_summary, mark_summary_follows
from mindroom.history.types import HistoryPreparationInputs, ScopeSummary
from mindroom.history.warm_frames import (
    _clear_fork_frames,
    has_fork_frame,
    lookup_fork_frame,
    remember_fork_frame,
    warm_frame_key,
)
from mindroom.llm.errors import (
    MALFORMED_TOOL_CALL,
    QUOTA_EXHAUSTED,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ContextWindowExceeded,
    ModelSafeguardRefusal,
    ModelStageError,
    ProviderError,
    ProviderUnavailable,
    WarmCacheUnavailableError,
)
from mindroom.llm.events import RunFinished
from mindroom.llm.media import Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message, is_transient_context, render_transient_context
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    EXTENDED_PROMPT_CACHE,
    FIXED_5M_PROMPT_CACHE,
    FIXED_24H_PROMPT_CACHE,
    PromptCachePolicy,
)
from mindroom.llm.provider import (
    Capabilities,
    ModelIdentity,
    ModelRequest,
    NativeCompactionReplay,
    RequestOverrides,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    ToolSpec,
    TurnCompleted,
    UsageReported,
    complete,
)
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.media_inputs import MediaInputs
from mindroom.native_compaction import replay_basis
from mindroom.prompts import CODEX_DEFAULT_INSTRUCTIONS, COMPACTION_SUMMARY_PROMPT
from mindroom.providers import registry
from mindroom.providers.claude_code.session import SESSIONS
from mindroom.providers.claude_sdk_process import ClaudeProcess
from mindroom.providers.live_sessions import temporary_storage_live_sessions
from mindroom.providers.openai import build as openai_build
from mindroom.providers.openai import codex_usage
from mindroom.providers.openai.build import ProviderRuntime, build_provider
from mindroom.providers.openai.codex_auth import borrow_managed_codex_login, user_codex_home, write_codex_auth
from mindroom.providers.pipeline import fallback as fallback_stage
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.guidance_retry import guidance_retry_stream
from mindroom.providers.pipeline.prompt_hold import prompt_hold_path
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider
from mindroom.run_storage import RunStorage
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.store import persist_to
from mindroom.tool_system.context_scope import detached_requester_context
from mindroom.tool_system.runtime_context import DetachedRequesterContext, live_config_context
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from mindroom.turn_restrictions import TurnRestrictions
from tests.authorization_helpers import isolated_membership_index
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call, usage
from tests.fakes.summary_model import formatted_summary, summary_model, summary_steps, summary_turn
from tests.history_helpers import (
    _ALL_HISTORY_SETTINGS,
    TEST_AGENT_SCOPE,
    TOOL_RESULT,
    RecordingCompactionLifecycle,
    SummaryCalls,
    _completed_run,
    _make_config,
    _session,
    record_native_checkpoint,
    stamp_request_identity,
    summary_rows_of,
)
from tests.providers.anthropic_family_support import isolated_provider_environment, provider_for, sse_reply
from tests.providers.claude_code.support import CONVERSATION, fake_cli, text_turn
from tests.providers.gemini_ollama_support import build_adapter as build_gemini_adapter
from tests.providers.gemini_ollama_support import runtime_paths_for
from tests.providers.golden_support import httpx2_transport, pipeline_provider, sse_response, streamed_reply
from tests.providers.openai_family_support import openai_family_adapter, unsigned_jwt, write_cli_logins
from tests.support.sessions import delete_runs, seed_session
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import httpx

    from mindroom.llm.provider import ModelProvider, StopReason
    from mindroom.providers.claude_code.session import LiveSession
    from tests.providers.golden_support import SentRequest

_ID = ModelIdentity(id="scripted-model", provider="Synthetic")
_SYS = (Message(role="system", content="You help."),)
_TOOL = ToolSpec(name="search", description="Search", parameters={"type": "object"}, strict=None)
_TS = 1_700_000_000


class _StructuredAnswer(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def _reset_fork_frames() -> Iterator[None]:
    _clear_fork_frames()
    yield
    _clear_fork_frames()


def _msg(role: str, content: str | None) -> Message:
    return Message(role=role, content=content)


def _answered(
    model: ModelProvider,
    req: ModelRequest,
    text: str = "Hello",
    reported: int = 1_000,
    ts: int = _TS,
) -> Message:
    reply = Message(
        role="assistant",
        content=text,
        created_at=ts,
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=reported, output_tokens=10)),
        meta=MessageMeta(model=ModelProvenance(model.identity.id, model.identity.provider)),
    )
    stamp_request_identity(reply, model, req)
    return reply


def _raise_step(error: BaseException) -> Await:
    async def _raise() -> None:
        raise error

    return Await(_raise)


def _wait_step(started: asyncio.Event) -> Await:
    async def _wait() -> None:
        started.set()
        await asyncio.Future()

    return Await(_wait)


async def _broken_usage(*_args: object, **_attempt_details: object) -> None:
    msg = "disk full"
    raise OSError(msg)


def _fork_config(tmp_path: Path, **comp_kw: Any) -> tuple[Any, Any, Any]:  # noqa: ANN401
    models = {
        "default": ModelConfig(provider="openai", id="scripted-model", context_window=100_000),
        "other": ModelConfig(provider="openai", id="other-model", context_window=100_000),
    }
    config, paths = _make_config(tmp_path, defaults_compaction=CompactionConfig(enabled=True, **comp_kw), models=models)
    config.prompts.pop("COMPACTION_SUMMARY_PROMPT")
    return config, paths, create_session_storage("test_agent", config, paths, execution_identity=None)


def _scope_ctx(storage: Any, sid: str, config: Any, paths: Any) -> ScopeSessionContext:  # noqa: ANN401
    factory = lambda: create_session_storage("test_agent", config, paths, execution_identity=None)  # noqa: E731
    return ScopeSessionContext(TEST_AGENT_SCOPE, storage, storage.load_session(sid), sid, factory)


def _inputs(config: Any, *, compaction_model: str | None = None) -> HistoryPreparationInputs:  # noqa: ANN401
    settings = config.resolve_scope("test_agent").history_settings
    if compaction_model is not None:
        settings = replace(
            settings,
            compaction_config=settings.compaction_config.model_copy(update={"model": compaction_model}),
        )
    plan = _resolve_history_execution_plan(
        config=config,
        history_settings=settings,
        active_model_name="default",
        active_context_window=None,
    )
    return HistoryPreparationInputs(history_settings=settings, execution_plan=plan)


def _install_default(mp: pytest.MonkeyPatch, model: ModelProvider, **extra: Any) -> None:  # noqa: ANN401
    install_model_providers(
        mp,
        {"default": summary_model(model_id=model.identity.id, provider=model.identity.provider), **extra},
    )


def _warm_run(
    model: ScriptedModel,
    tpl: ModelRequest,
    reported: int,
    ts: int | None = None,
    run_id: str = "r1",
) -> RunRecord:
    u = _msg("user", "q1")
    a = _answered(model, replace(tpl, messages=(*_SYS, u)), "a1", reported, int(time.time()) if ts is None else ts)
    return _completed_run(run_id, messages=[u, a])


def _warm_fork(
    model: ScriptedModel | None = None,
    reported: int = 1_000,
    window: int = 100_000,
    **req_kw: object,
) -> tuple[ScriptedModel, SummaryFork]:
    active = model or ScriptedModel([])
    first = ModelRequest(messages=(*_SYS, _msg("user", "Hi")), **{"tools": (_TOOL,), **req_kw})  # type: ignore[arg-type]
    live = replace(first, messages=(*first.messages, _answered(active, first, reported=reported)))
    return active, SummaryFork(RequestSizer(active, "openai"), live, window, 4_096, False)


def _gate(
    fork: SummaryFork,
    *,
    identity: ModelIdentity | None = None,
    now: float = _TS + 50.0,
) -> tuple[ModelRequest | None, str | None]:
    return prepare_fork_request(
        fork,
        summary_prompt="Summarize",
        summary_model_identity=identity or fork.sizer.model.identity,
        now=now,
    )


def _summarizer(
    primary: ModelProvider,
    *,
    fallback: ModelProvider | None = None,
    on_usage: Any = None,  # noqa: ANN401
    timeout_s: float = 10.0,
    sid: str = "sess-matrix",
) -> Summarizer:
    fb = SummaryModel(fallback, "fallback", 50_000) if fallback else None
    return Summarizer(
        SummaryModel(primary, "primary", 50_000),
        "Summarize the conversation in plain text.",
        timeout_s,
        _ALL_HISTORY_SETTINGS,
        sid,
        TEST_AGENT_SCOPE,
        on_usage,
        primary_input_budget_tokens=50_000,
        fallbacks=(fb,) if fb is not None else (),
    )


def _responses_sse(
    n: int,
    text: str,
    *,
    input_tokens: int,
    cached_tokens: int | None = None,
    tool: str | None = None,
) -> httpx.Response:
    toks: dict[str, Any] = {"input_tokens": input_tokens, "output_tokens": 25, "total_tokens": input_tokens + 25}
    if cached_tokens is not None:
        toks["input_tokens_details"] = {"cached_tokens": cached_tokens}
    item = {
        "id": f"msg_{n}",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    if tool is not None:
        item = {
            "id": f"fc_{n}",
            "type": "function_call",
            "call_id": f"call_{n}",
            "name": tool,
            "arguments": "{}",
            "status": "completed",
        }
    return streamed_reply(
        {
            "id": f"resp_{n}",
            "object": "response",
            "created_at": 1,
            "model": "gpt-5.4",
            "status": "completed",
            "incomplete_details": None,
            "error": None,
            "output": [item],
            "usage": toks,
        },
    )


async def _wire_fork(
    model: ModelProvider,
    provider: str,
    req: ModelRequest,
    *,
    mid_turn: bool = False,
    reserve: int = 16_384,
) -> str:
    fork = SummaryFork(RequestSizer(model, provider), req, 200_000, reserve, mid_turn)
    fork_req, reason = prepare_fork_request(
        fork,
        summary_prompt=COMPACTION_SUMMARY_PROMPT,
        summary_model_identity=model.identity,
    )
    assert (reason, fork_req is not None) == (None, True)
    assert fork_req is not None
    assert fork_req.overrides.prompt_cache_ttl == "5m"
    if req.prompt_hold is not None:
        assert fork_req.prompt_hold_pin == []
    return await request_compaction_summary(
        model=model,
        request=fork_req,
        timeout_seconds=10.0,
        on_usage=None,
        reject_tool_calls=True,
    )


# ---------------------------------------------------------------------------
# Unit tests: retry guard, request anchor metadata, summary_call, summary_fork
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guidance_retry_stream_skips_retry_when_caller_retries() -> None:
    malformed = ProviderError("malformed", provider="gemini", code=MALFORMED_TOOL_CALL)
    inner = ScriptedModel([[_raise_step(malformed)], summary_steps("recovered")])
    req = ModelRequest(messages=(_msg("user", "compact"),), overrides=RequestOverrides(transient_retries="caller"))
    with pytest.raises(ProviderError) as exc_info:
        await complete(WrappedProvider(inner, guidance_retry_stream), req)
    assert (exc_info.value.code, len(inner.requests)) == (MALFORMED_TOOL_CALL, 1)

    retry_inner = ScriptedModel([[_raise_step(malformed)], summary_steps("recovered")])
    turn = await complete(
        WrappedProvider(retry_inner, guidance_retry_stream),
        ModelRequest(messages=(_msg("user", "hi"),)),
    )
    assert (turn.content, len(retry_inner.requests)) == ("recovered", 2)


def test_request_size_exposes_usage_anchor_index() -> None:
    model = ScriptedModel([])
    sizer = RequestSizer(model, "openai")
    first = ModelRequest(messages=(*_SYS, _msg("user", "Hi")))
    later = replace(
        first,
        messages=(*first.messages, _answered(model, first, reported=1_200, ts=_TS + 123), _msg("user", "More")),
    )

    anchored = sizer.size(later)
    assert (anchored.reported, anchored.anchor_index) == (True, 2)
    assert anchored == RequestSize(1_200 + model.request_tokens(later, start=2), reported=True)
    unanchored = sizer.size(first)
    assert (unanchored.reported, unanchored.anchor_index) == (False, None)


def test_execution_plan_exposes_compaction_context_window(tmp_path: Path) -> None:
    models = {
        "default": ModelConfig(provider="openai", id="main", context_window=100_000),
        "summary": ModelConfig(provider="openai", id="small", context_window=32_000),
        "no_window": ModelConfig(provider="openai", id="unknown", context_window=None),
    }
    config, _ = _make_config(tmp_path, models=models)
    for model_name, active_win, expected in [
        (None, None, 100_000),
        ("summary", None, 32_000),
        ("no_window", 100_000, None),
    ]:
        settings = replace(_ALL_HISTORY_SETTINGS, compaction_config=CompactionConfig(enabled=True, model=model_name))
        plan = _resolve_history_execution_plan(
            config=config,
            history_settings=settings,
            active_model_name="default",
            active_context_window=active_win,
        )
        assert plan.compaction_context_window == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["end", "tool_use"])
async def test_request_compaction_summary_rejects_tool_calls_after_billing(stop_reason: str) -> None:
    tc = tool_call("search", "call_1")
    metrics = MessageMetrics(tokens=TokenCounts(input_tokens=400, output_tokens=20, cache_read_tokens=300))
    assistant = Message(role="assistant", content="Summary", tool_calls=[tc], metrics=metrics)
    model = ScriptedModel(
        [[UsageReported(metrics), ToolCallReady(tc), TurnCompleted(message=assistant, stop_reason=stop_reason)]],
    )
    recorded: list[MessageMetrics] = []

    async def on_usage(_identity: ModelIdentity, u: MessageMetrics, **_attempt_details: object) -> None:
        recorded.append(u)

    req = ModelRequest(messages=(_msg("user", "compact"),))
    with pytest.raises(CompactionForkToolCallError):
        await request_compaction_summary(
            model=model,
            request=req,
            timeout_seconds=10.0,
            on_usage=on_usage,
            reject_tool_calls=True,
        )
    assert (len(recorded), recorded[0].tokens.cache_read_tokens) == (1, 300)


@pytest.mark.asyncio
async def test_request_compaction_summary_warns_on_usage_error_and_propagates_timeout_and_cancellation() -> None:
    metrics = MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=10))
    turn = TurnCompleted(message=Message(role="assistant", content="summary", metrics=metrics), stop_reason="end")
    call = partial(
        request_compaction_summary,
        request=ModelRequest(messages=(_msg("user", "compact"),)),
        reject_tool_calls=True,
    )

    with capture_logs() as logs:
        assert (
            await call(
                model=ScriptedModel([[UsageReported(metrics), turn]]),
                timeout_seconds=10.0,
                on_usage=_broken_usage,
            )
            == "summary"
        )
    assert any(entry.get("event") == "compaction_summary_usage_save_failed" for entry in logs)

    with pytest.raises(_CompactionSummaryTimeoutError):
        await call(
            model=ScriptedModel([[Await(lambda: asyncio.sleep(0.05)), turn]]),
            timeout_seconds=0.01,
            on_usage=None,
        )

    started = asyncio.Event()
    task = asyncio.create_task(
        call(model=ScriptedModel([[_wait_step(started), turn]]), timeout_seconds=10.0, on_usage=None),
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize(
    ("family", "provider", "model_id", "extra", "api", "expected"),
    [
        ("anthropic", "anthropic", "claude-sonnet-5", {}, None, EXTENDED_PROMPT_CACHE),
        ("anthropic", "anthropic", "claude-sonnet-5", {"extended_cache_time": False}, None, FIXED_5M_PROMPT_CACHE),
        ("anthropic", "anthropic", "claude-sonnet-5", {"cache_system_prompt": False}, None, None),
        ("openai", "openrouter", "anthropic/claude-sonnet-5", {}, None, EXTENDED_PROMPT_CACHE),
        ("openai", "openrouter", "~anthropic/claude-sonnet-5", {}, None, EXTENDED_PROMPT_CACHE),
        (
            "openai",
            "openrouter",
            "anthropic/claude-sonnet-5",
            {"extended_cache_time": False},
            None,
            FIXED_5M_PROMPT_CACHE,
        ),
        ("openai", "openrouter", "anthropic/claude-sonnet-5", {"cache_system_prompt": False}, None, None),
        ("openai", "openrouter", "openai/gpt-5", {}, None, ELASTIC_PROMPT_CACHE),
        ("openai", "openrouter", "openai/gpt-5", {"cache_system_prompt": False}, None, None),
        ("openai", "deepseek", "deepseek-chat", {}, None, ELASTIC_PROMPT_CACHE),
        ("openai", "openai", "gpt-5", {}, "responses", ELASTIC_PROMPT_CACHE),
        ("openai", "openai", "gpt-5", {"cache_system_prompt": False}, "chat_completions", None),
        (
            "openai",
            "openai",
            "gpt-5",
            {"prompt_cache_retention": "24h"},
            "responses",
            PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        (
            "openai",
            "openai",
            "gpt-5",
            {"prompt_cache_retention": "24h"},
            "chat_completions",
            PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds),
        ),
        ("openai", "openai", "gpt-5", {"cache_system_prompt": False}, "responses", None),
        ("claude_code", "claude_code", "claude-sonnet-5", {}, None, "live_session"),
    ],
)
def test_provider_capabilities_prompt_cache_policy(
    tmp_path: Path,
    family: str,
    provider: str,
    model_id: str,
    extra: dict[str, Any],
    api: str | None,
    expected: PromptCachePolicy | str | None,
) -> None:
    from mindroom.config.models import ModelConfig  # noqa: PLC0415
    from mindroom.providers.claude_code.builder import build_provider as build_claude_code  # noqa: PLC0415

    spec: dict[str, Any] = {"provider": provider, "id": model_id, "extra_kwargs": {"api_key": "k", **extra}}
    if api is not None:
        spec["api"] = api
    with isolated_provider_environment():
        if family == "anthropic":
            client = httpx2.AsyncClient(transport=httpx2_transport(lambda _req: sse_reply([])))
            built = provider_for(spec, tmp_path, client)
        elif family == "openai":
            built = openai_family_adapter(spec, tmp_path, lambda _req: pytest.fail("unexpected HTTP"))
        else:
            _, runtime_paths = _make_config(tmp_path)
            built = build_claude_code(
                ModelConfig(provider=provider, id=model_id),
                runtime_paths,
                execution_identity=None,
                auto_install=False,
            )
    policy = built.capabilities.prompt_cache
    if expected == "live_session":
        assert policy is not None
        assert policy.live_session_only
        assert not policy.fixed_ttl
        assert policy.warm_ttl_seconds == policy.cold_ttl_seconds == CLAUDE_CODE_PARKED_TTL_SECONDS
    else:
        assert policy == expected


def test_prepare_fork_request_happy_path_preserves_prefix_and_pins_hold(tmp_path: Path) -> None:
    hold_path = tmp_path / "hold.json"
    model, fork = _warm_fork(prompt_hold=hold_path, retry_budget=object(), refused_routes={"primary"})
    fork_req, reason = prepare_fork_request(
        fork,
        summary_prompt="CUSTOM PROMPT",
        summary_model_identity=model.identity,
        now=_TS + 100.0,
    )
    assert reason is None
    assert fork_req is not None
    assert (fork_req.tools, fork_req.messages[:-1]) == (fork.request.tools, fork.request.messages)
    assert (fork_req.overrides.transient_retries, fork_req.overrides.prompt_cache) == ("caller", True)
    assert (fork_req.prompt_hold, fork_req.prompt_hold_pin, fork_req.retry_budget) == (hold_path, [], None)
    assert fork_req.refused_routes is None
    prompt_text = str(fork_req.messages[-1].content)
    assert fork_req.messages[-1].role == "user"
    assert is_transient_context(fork_req.messages[-1].content)
    assert "CUSTOM PROMPT" in prompt_text
    assert "<mindroom_transient_context>" in prompt_text
    assert "Do NOT copy or project standing system-prompt rules" in prompt_text


def test_prepare_fork_request_gates() -> None:
    _, fork = _warm_fork()
    assert _gate(fork, identity=ModelIdentity(id="other", provider="Synthetic")) == (None, "different_model")

    unanchored = Message(role="assistant", content="Unanchored", created_at=_TS + 10)
    older_msgs = (*fork.request.messages, _msg("user", "More"), unanchored)
    uncached = ScriptedModel([], capabilities=Capabilities(prompt_cache=None))
    alice_routed = ScriptedModel([], model_params={"prompt_cache_key": "cache-alice", "session_id": "sess-alice"})
    bob_routed = ScriptedModel([], model_params={"prompt_cache_key": "cache-bob", "session_id": "sess-bob"})
    _, alice_fork = _warm_fork(alice_routed)
    assert _gate(alice_fork)[1] is None
    bob_against_alice = replace(alice_fork, sizer=RequestSizer(bob_routed, "openai"))
    unbound_against_alice = replace(alice_fork, sizer=RequestSizer(ScriptedModel([]), "openai"))
    missing_route = replace(
        alice_fork.request.messages[-1],
        meta=replace(alice_fork.request.messages[-1].meta, cache_routing=None),
    )
    routed_without_stamp = replace(
        alice_fork,
        request=replace(alice_fork.request, messages=(*alice_fork.request.messages[:-1], missing_route)),
    )
    legacy_answer = replace(
        missing_route,
        meta=replace(missing_route.meta, request_identity="a" * 64, cache_routing="b" * 64),
    )
    legacy_fork = replace(
        alice_fork,
        request=replace(alice_fork.request, messages=(*alice_fork.request.messages[:-1], legacy_answer)),
    )
    other_answer = replace(
        fork.request.messages[-1],
        meta=MessageMeta(model=ModelProvenance("other-model", "Synthetic")),
    )
    foreign_reply = replace(fork.request, messages=(*fork.request.messages, _msg("user", "More"), other_answer))
    other_route = replace(fork, request=foreign_reply)
    for bad_fork, expected in [
        (other_route, "route_mismatch"),
        (_warm_fork(uncached)[1], "prompt_cache_disabled"),
        (_warm_fork(overrides=RequestOverrides(prompt_cache=False))[1], "prompt_cache_disabled"),
        (
            _warm_fork(native_compaction=NativeCompactionReplay(route="r", threshold=50_000))[1],
            "native_basis_unproven",
        ),
        (_warm_fork(output_schema=_StructuredAnswer)[1], "output_schema_set"),
        (_warm_fork(tool_choice="none")[1], "tool_choice_set"),
        (replace(fork, request=replace(fork.request, messages=fork.request.messages[:2])), "no_assistant_anchor"),
        (replace(fork, request=replace(fork.request, messages=older_msgs)), "prefix_unverified"),
        (bob_against_alice, "routing_key_mismatch"),
        (unbound_against_alice, "routing_key_mismatch"),
        (routed_without_stamp, "routing_key_mismatch"),
        (legacy_fork, "prefix_unverified"),
        (_warm_fork(reported=95_000, window=100_000)[1], "exceeds_context_window"),
    ]:
        assert _gate(bad_fork) == (None, expected)

    assert _gate(fork, now=_TS + 239.0)[1] is None
    assert _gate(fork, now=_TS + 240.0) == (None, "cache_cold")
    assert _gate(fork, now=_TS - 1.0) == (None, "cache_cold")
    ext_model = ScriptedModel(
        [],
        identity=ModelIdentity(id="claude-sonnet-5", provider="Anthropic"),
        capabilities=Capabilities(prompt_cache=EXTENDED_PROMPT_CACHE),
    )
    _, ext_fork = _warm_fork(ext_model)
    assert _gate(ext_fork, now=_TS + 3299.0)[1] is None
    assert _gate(ext_fork, now=_TS + 3300.0) == (None, "cache_cold")


@pytest.mark.asyncio
async def test_warm_only_fork_rechecks_routing_at_send() -> None:
    model, fork = _warm_fork()
    request, reason = prepare_fork_request(
        fork,
        summary_prompt="Summarize",
        summary_model_identity=model.identity,
        now=_TS + 50,
        clock=lambda: _TS + 50,
        fork_only=True,
    )
    assert request is not None
    assert reason is None
    model.model_params = {"prompt_cache_key": "changed after the fork was prepared"}

    with pytest.raises(WarmCacheUnavailableError, match="routing_key_mismatch"):
        await request.on_send({"model": model.identity.id})


def test_summary_fork_can_reuse_warm_cache_even_with_aggregate_usage() -> None:
    model, fork = _warm_fork()
    newest = fork.request.messages[-1]
    newest.meta = replace(newest.meta, aggregate_usage=True)
    assert not fork.sizer.size(fork.request, now=_TS + 50).reported
    assert _gate(fork)[1] is None
    # It was a long request: the cache could have been touched more than four minutes ago.
    newest.metrics.duration = 220.0
    assert _gate(fork, identity=model.identity) == (None, "cache_cold")


@pytest.mark.parametrize("context_unavailable", [False, True])
def test_idle_fork_skips_when_provider_explicitly_cached_nothing(*, context_unavailable: bool) -> None:
    model = ScriptedModel([], capabilities=Capabilities(prompt_cache=FIXED_5M_PROMPT_CACHE))
    _, fork = _warm_fork(model)
    metrics = fork.request.messages[-1].metrics
    metrics.context_unavailable = context_unavailable
    metrics.context = None if context_unavailable else TokenCounts(input_tokens=500)
    assert prepare_fork_request(
        fork,
        summary_prompt="Summarize",
        summary_model_identity=model.identity,
        now=_TS + 50,
        fork_only=True,
    ) == (None, "cache_not_populated")
    assert _gate(fork)[1] is None  # Manual and foreground behavior is unchanged.


def test_holds_fold_basis_checks_summary_runs_content_and_digests() -> None:
    r1 = _completed_run("r1", messages=[_msg("user", "hello"), _msg("assistant", "world")])
    r2 = _completed_run("r2", messages=[_msg("user", "next"), _msg("assistant", "done")])
    smsg = compaction_summary_message("Prior facts", run_local=False)
    hist = [smsg, replace(r1.messages[0], from_history=True), replace(r1.messages[1], from_history=True)]

    assert _holds_fold_basis(hist, basis_summary="Prior facts", basis_runs=[r1], scope=TEST_AGENT_SCOPE)
    assert _holds_fold_basis(hist, basis_summary="  Prior facts \n", basis_runs=[r1], scope=TEST_AGENT_SCOPE)
    assert _holds_fold_basis(hist[1:], basis_summary=None, basis_runs=[r1], scope=TEST_AGENT_SCOPE)

    url_msg = Message(role="user", content="look", images=[Image(url="https://example.com/a.png")])
    url_run = replace(r1, messages=[url_msg, r1.messages[1]])
    edited = [smsg, replace(r1.messages[0], content="redacted", from_history=True), hist[2]]
    for bad_h, bad_s, bad_r in [
        (hist, "Prior facts", [r1, r2]),
        (hist, "Prior facts", []),
        (hist, "Different", [r1]),
        (hist, None, [r1]),
        (hist[1:], "Prior facts", [r1]),
        ([smsg, smsg, *hist[1:]], "Prior facts", [r1]),
        ([replace(smsg, content="broken summary"), *hist[1:]], "Prior facts", [r1]),
        (edited, "Prior facts", [r1]),
        ([replace(url_msg, from_history=True), hist[2]], None, [url_run]),
    ]:
        assert not _holds_fold_basis(bad_h, basis_summary=bad_s, basis_runs=bad_r, scope=TEST_AGENT_SCOPE)


def test_fork_frame_lru_isolation_sanitization_and_eviction(tmp_path: Path) -> None:
    async def custom_on_send(_body: object) -> None:
        pass

    tpl = ModelRequest(
        messages=(_msg("user", "secret"),),
        tools=(_TOOL,),
        retry_budget=object(),
        on_send=custom_on_send,
        prompt_hold_pin=[{"h": 1}],
        refused_routes={"primary"},
    )
    key_a = (tmp_path / "a.db", "agent:code", "sess-1")
    remember_fork_frame(key_a, tpl, _SYS)
    remember_fork_frame(key_a, tpl.without_tools())
    found = lookup_fork_frame(key_a)
    assert found is not None
    stored_tpl, stored_sys = found
    assert (stored_tpl.messages, stored_tpl.retry_budget, stored_tpl.prompt_hold_pin) == ((), None, None)
    assert stored_tpl.refused_routes is None
    assert stored_tpl.on_send is not custom_on_send
    assert (stored_tpl.tools, stored_sys) == (tpl.tools, _SYS)
    assert lookup_fork_frame((tmp_path / "b.db", "agent:code", "sess-1")) is None
    assert lookup_fork_frame((tmp_path / "a.db", "agent:other", "sess-1")) is None

    for idx in range(255):
        remember_fork_frame((tmp_path / "a.db", "agent:code", f"extra-{idx}"), tpl, _SYS)
    assert has_fork_frame(key_a)  # A presence check must not promote the oldest frame.
    remember_fork_frame((tmp_path / "a.db", "agent:code", "extra-255"), tpl, _SYS)
    assert not has_fork_frame(key_a)
    assert lookup_fork_frame((tmp_path / "a.db", "agent:code", "extra-0")) is not None
    remember_fork_frame((tmp_path / "a.db", "agent:code", "extra-256"), tpl, _SYS)
    assert lookup_fork_frame((tmp_path / "a.db", "agent:code", "extra-0")) is not None
    assert lookup_fork_frame((tmp_path / "a.db", "agent:code", "extra-1")) is None

    # Omitting system_messages extracts leading role=="system" messages from the live request.
    live_key = warm_frame_key(tmp_path / "a.db", TEST_AGENT_SCOPE, "sess-live-split")
    live_req = ModelRequest(messages=(*_SYS, _msg("user", "u"), _msg("system", "mid-turn")), tools=(_TOOL,))
    remember_fork_frame(live_key, live_req)
    split_found = lookup_fork_frame(live_key)
    assert split_found is not None
    assert (split_found[0].messages, split_found[1]) == ((), _SYS)


def test_build_scope_fork_constructs_turnless_whole_history_request() -> None:
    run = _completed_run("r1", messages=[_msg("user", "hello"), _msg("assistant", "world")])
    mark_summary_follows(run.messages[0])
    summary = ScopeSummary(text="Earlier", updated_at=datetime.now(UTC))
    fork = build_scope_fork(
        sizer=RequestSizer(ScriptedModel([]), "openai"),
        template=ModelRequest(messages=()),
        system_messages=_SYS,
        context_window=100_000,
        reserve_tokens=4_096,
        scope=TEST_AGENT_SCOPE,
        summary=summary,
        runs=[run],
    )
    assert fork.mid_turn is False
    assert fork.request.messages[: len(_SYS)] == _SYS
    history = fork.request.messages[len(_SYS) :]
    stem, rendered, answer = history
    assert stem == replace(run.messages[0], from_history=True)
    assert rendered.content == compaction_summary_message("Earlier", run_local=False).content
    assert answer == replace(run.messages[1], from_history=True)
    assert _holds_fold_basis(history, basis_summary="Earlier", basis_runs=[run], scope=TEST_AGENT_SCOPE)


# ---------------------------------------------------------------------------
# Provider wire golden tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_wire_anthropic_direct_fork_preserves_prefix_tools_thinking_and_ladder(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            u = {"input_tokens": 1_200, "cache_creation_input_tokens": 800, "output_tokens": 20}
            return sse_reply([{"type": "text", "text": "Working."}], stop_reason="end_turn", usage=u)
        u = {"input_tokens": 50, "cache_read_input_tokens": 1_950, "output_tokens": 30}
        return sse_reply(
            [{"type": "text", "text": "Forked Anthropic summary"}],
            stop_reason="end_turn",
            usage=u,
        )

    with isolated_provider_environment():
        extra = {
            "api_key": "test-key",
            "thinking": {"type": "adaptive", "display": "summarized"},
            "cache_system_prompt": True,
            "extended_cache_time": True,
        }
        client = httpx2.AsyncClient(transport=httpx2_transport(respond))
        model = pipeline_provider(
            provider_for({"provider": "anthropic", "id": "claude-sonnet-5", "extra_kwargs": extra}, tmp_path, client),
        )
        bg_params = {
            "type": "object",
            "properties": {"command": {"type": "string"}, "background_after": {"type": "integer"}},
            "required": ["command"],
        }
        bg_tool = ToolSpec(name="shell", description="Run shell.", parameters=bg_params, strict=None)
        live = ModelRequest(messages=(*_SYS, _msg("user", "Run tests.")), tools=(bg_tool,))
        turn = await complete(model, live)
        stamp_request_identity(turn.message, model, live)
        fork = SummaryFork(
            RequestSizer(model, "anthropic"),
            replace(live, messages=(*live.messages, turn.message)),
            200_000,
            16_384,
            False,
        )
        prompt = COMPACTION_SUMMARY_PROMPT + format_compaction_focus("Keep completed checks.")
        summary, _ = await summarize_runs(
            replace(_summarizer(model), prompt=prompt),
            None,
            [_completed_run("one", messages=list(fork.request.messages[1:]))],
            fork=fork,
            model=model,
            max_summary_tokens=estimate_summary_text_tokens("", model, upper_bound=True) + 256,
        )

    assert summary == "Forked Anthropic summary"
    live_body, fork_body = bodies
    assert live_body["tools"][-1]["cache_control"].pop("ttl") == "1h"
    assert live_body["system"][0]["cache_control"].pop("ttl") == "1h"
    assert fork_body["tools"] == live_body["tools"]
    assert "background_after" in fork_body["tools"][0]["input_schema"]["properties"]
    assert fork_body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert (fork_body["system"], fork_body["thinking"]) == (live_body["system"], live_body["thinking"])
    assert "tool_choice" not in fork_body
    assert fork_body["max_tokens"] == live_body["max_tokens"] > 256
    directive = next(b["text"] for b in fork_body["messages"][-1]["content"] if "text" in b)
    assert prompt + "\n\nWrite the summary body in at most 256 tokens." in directive
    assert all("cache_control" not in b for b in fork_body["messages"][-1]["content"])
    assert any(isinstance(b, dict) and "cache_control" in b for m in fork_body["messages"][:-1] for b in m["content"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "request_params", "skip_reason"),
    [
        ("openrouter/auto-code", {}, "model_not_pinned"),
        ("openrouter/free", {}, "model_not_pinned"),
        ("@preset/fast", {}, "model_not_pinned"),
        ("openai/gpt-6.2-sol", {"extra_body": {"fallbacks": []}}, "model_not_pinned"),
        ("openai/gpt-6.2-sol", {"extra_body": {"route": "fallback"}}, "model_not_pinned"),
        ("openai/gpt-6.2-sol", {"preset": "@preset/fast"}, "model_not_pinned"),
        (
            "anthropic/claude-opus-5.6",
            {"tools": [{"type": "function", "function": {"name": "search"}, "cache_control": {"type": "ephemeral"}}]},
            "authored_cache_markers",
        ),
        ("anthropic/claude-opus-5.6", {}, "cache_cold"),
    ],
)
async def test_wire_idle_fork_skips_when_model_or_cache_at_dispatch_is_unproven(
    tmp_path: Path,
    model_id: str,
    request_params: dict[str, object],
    skip_reason: str,
) -> None:
    sent: list[dict[str, Any]] = []

    def respond(request: SentRequest) -> httpx.Response:
        sent.append(json.loads(request.content))
        choice = {"index": 0, "message": {"role": "assistant", "content": "Summary"}, "finish_reason": "stop"}
        return streamed_reply({"id": "reply", "created": 1, "model": model_id, "choices": [choice]})

    cfg = {
        "provider": "openrouter",
        "id": model_id,
        "extra_kwargs": {"api_key": "test-key", "request_params": request_params},
    }
    model = pipeline_provider(openai_family_adapter(cfg, tmp_path, respond))
    request = ModelRequest(messages=(*_SYS, _msg("user", "Hi")), tools=(_TOOL,))
    answer = _answered(model, request)
    run = _completed_run("run", messages=[request.messages[-1], answer])
    fork = SummaryFork(
        RequestSizer(model, "openrouter"),
        replace(request, messages=(*request.messages, answer)),
        100_000,
        4_096,
        False,
    )
    # The route advertises a one-hour cache even when the authored five-minute marker replaced its ladder.
    now: float = _TS + (360 if skip_reason == "authored_cache_markers" else 50)
    summarizer = replace(_summarizer(model), clock=lambda: now)

    def expire_cache() -> None:
        nonlocal now
        now = _TS + EXTENDED_PROMPT_CACHE.warm_ttl_seconds

    idle = replace(summarizer, before_request=expire_cache) if skip_reason == "cache_cold" else summarizer
    with capture_logs() as logs:
        assert await summarize_chunk(idle, None, [run], state=ChunkState(idle.model, fork=fork, fork_only=True)) is None
    assert not sent
    assert any(
        log.get("compaction_strategy") == "skipped" and log.get("fork_skip_reason") == skip_reason for log in logs
    )

    # The same candidate can still be sent by the manual path while its configured policy says it is warm.
    now = _TS + 50 if skip_reason == "cache_cold" else now
    chunk = await summarize_chunk(summarizer, None, [run], state=ChunkState(summarizer.model, fork=fork))
    assert chunk is not None
    assert chunk.summary == "Summary"
    assert len(sent) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "cache_details", "idle_sends"),
    [
        ("~anthropic/claude-opus-5.6", {"cached_tokens": 0, "cache_write_tokens": 0}, 0),
        ("anthropic/claude-opus-5.6", {"cached_tokens": 0}, 1),
        ("anthropic/claude-opus-5.6", {"cached_tokens": 0, "cache_write_tokens": 400}, 1),
        ("openai/gpt-6.2-sol", {"cached_tokens": 0}, 1),
        ("openai/gpt-6.2-sol", {"cached_tokens": 0, "cache_write_tokens": 0}, 1),
    ],
    ids=["claude-cold", "claude-write-omitted", "claude-warm", "implicit-write-omitted", "implicit-zero"],
)
async def test_wire_idle_fork_checks_openrouter_breakpoint_cache_usage(
    tmp_path: Path,
    model_id: str,
    cache_details: dict[str, int],
    idle_sends: int,
) -> None:
    sent = 0

    def respond(_request: SentRequest) -> httpx.Response:
        nonlocal sent
        sent += 1
        base = {"id": "reply", "object": "chat.completion.chunk", "created": 1, "model": model_id}
        usage = {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520}
        choice = {"index": 0, "delta": {"content": "Summary"}, "finish_reason": "stop"}
        chunks = [
            {**base, "choices": [choice], "usage": {**usage, "prompt_tokens_details": cache_details}},
            {**base, "choices": [], "usage": {"prompt_tokens": 0, "completion_tokens": 5, "total_tokens": 5}},
        ]
        return sse_response([*chunks, "[DONE]"])

    cfg = {"provider": "openrouter", "id": model_id, "extra_kwargs": {"api_key": "test-key"}}
    model = pipeline_provider(openai_family_adapter(cfg, tmp_path, respond))
    request = ModelRequest(messages=(*_SYS, _msg("user", "Hi")), tools=(_TOOL,))
    answer = (await complete(model, request)).message
    answer.created_at = _TS
    stamp_request_identity(answer, model, request)
    answer = Message.from_dict(answer.to_dict())
    run = _completed_run("run", messages=[request.messages[-1], answer])
    live = replace(request, messages=(*request.messages, answer))
    fork = SummaryFork(RequestSizer(model, "openrouter"), live, 100_000, 4_096, False)
    summarizer = replace(_summarizer(model), clock=lambda: _TS + 50)
    state = ChunkState(summarizer.model, fork=fork, fork_only=True)

    assert answer.metrics.tokens.total_tokens == 525
    assert answer.metrics.context == (None if idle_sends else TokenCounts(input_tokens=500))
    assert sent == 1
    with capture_logs() as logs:
        chunk = await summarize_chunk(summarizer, None, [run], state=state)
    assert sent - 1 == idle_sends
    if idle_sends:
        assert chunk is not None
        assert chunk.summary == "Summary"
    else:
        assert chunk is None
        assert any(log.get("fork_skip_reason") == "cache_not_populated" for log in logs)


@pytest.mark.asyncio
async def test_wire_openrouter_claude_prompt_hold_fork_is_read_only(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []
    model_id = "anthropic/claude-opus-5.6"

    def respond(request: Any) -> httpx.Response:  # noqa: ANN401
        bodies.append(json.loads(request.content))
        n = len(bodies)
        text = "Held fork summary" if n == 3 else f"reply-{n}"
        choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        toks = {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520}
        return streamed_reply({"id": f"gen-{n}", "created": 1, "model": model_id, "choices": [choice], "usage": toks})

    extra = {"api_key": "test-key", "cache_system_prompt": True, "extended_cache_time": True}
    cfg = {"provider": "openrouter", "id": model_id, "extra_kwargs": extra}
    model = pipeline_provider(openai_family_adapter(cfg, tmp_path, respond))
    db_path = tmp_path / "data" / "sessions" / "agent.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    hold_path = prompt_hold_path(db_path, "sess-1")
    u1, u2 = _msg("user", "First"), _msg("user", "Second")

    t1 = await complete(
        model,
        ModelRequest(messages=(_msg("system", "System v1."), u1), tools=(_TOOL,), prompt_hold=hold_path),
    )
    m2 = (_msg("system", "System v2."), u1, t1.message, u2)
    t2 = await complete(model, ModelRequest(messages=m2, tools=(_TOOL,), prompt_hold=hold_path))
    # The model loop, not the wire adapter, stamps cache routing on the completed answer.
    t2.message.meta = replace(t2.message.meta, cache_routing=model.cache_route_key)
    age_40m = int(time.time()) - 40 * 60
    t2.message.created_at = age_40m
    assert hold_path.exists()
    os.utime(hold_path, (age_40m, age_40m))
    before = (hold_path.read_bytes(), hold_path.stat().st_mtime_ns)

    parent = ModelRequest(messages=(*m2, t2.message), tools=(_TOOL,), prompt_hold=hold_path)
    sizer = RequestSizer(model, "openrouter")
    fork, reason = prepare_fork_request(
        SummaryFork(sizer, parent, 200_000, 16_384, False),
        summary_prompt="Summarize",
        summary_model_identity=model.identity,
    )
    assert reason is None
    assert fork is not None
    assert fork.overrides.prompt_cache_ttl == "5m"
    assert sizer.size(fork).cache.is_warm
    assert model.context_key(fork) == model.context_key(replace(fork, overrides=parent.overrides))
    assert request_prefixes(model, fork)[len(m2)] == t2.message.meta.request_identity
    summary = await complete(model, fork)
    assert summary.content == "Held fork summary"
    assert (hold_path.read_bytes(), hold_path.stat().st_mtime_ns) == before
    fork_body = bodies[2]
    assert fork_body["messages"][0]["content"][0]["text"] == "System v1."
    assert fork_body["messages"][0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert any(
        "MindRoom system prompt update." in json.dumps(m.get("content", "")) for m in fork_body["messages"][1:-1]
    )
    assert all("cache_control" not in p for p in fork_body["messages"][-1]["content"])
    assert fork_body["tools"][-1]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
@pytest.mark.parametrize("cache_reload", [None, "request_params", "extra_body"])
async def test_wire_codex_fork_preserves_prompt_cache_key_and_session_id(
    tmp_path: Path,
    cache_reload: str | None,
) -> None:
    placeholders, paths = write_cli_logins(tmp_path), runtime_paths_for(tmp_path)
    recorded: list[tuple[dict[str, str], dict[str, Any]]] = []
    unbound_bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        recorded.append((dict(request.headers), json.loads(request.content)))
        n = len(recorded)
        text = "Initial answer" if n == 1 else "Codex forked summary"
        return _responses_sse(n, text, input_tokens=900, cached_tokens=700)

    model_cfg = ModelConfig(provider="codex", id="gpt-5.4", extra_kwargs={"codex_home": placeholders["<codex_home>"]})

    def make_codex(
        exec_id: ToolExecutionIdentity | None,
        handler: Callable[[httpx.Request], httpx.Response],
        config: ModelConfig = model_cfg,
    ) -> ModelProvider:
        rt = ProviderRuntime(
            runtime_paths=paths,
            execution_identity=exec_id,
            codex_default_instructions=CODEX_DEFAULT_INSTRUCTIONS,
            http_client=httpx2.AsyncClient(transport=httpx2_transport(handler)),
        )
        return pipeline_provider(build_provider(config, rt))

    exec_id = ToolExecutionIdentity(
        "matrix",
        "code",
        "@alice:example.org",
        "!room:example.org",
        "$t",
        "$t",
        "!room:example.org:$t",
    )
    active = make_codex(exec_id, respond)

    def respond_unbound(request: httpx.Request) -> httpx.Response:
        unbound_bodies.append(json.loads(request.content))
        return respond(request)

    unbound = make_codex(None, respond_unbound)
    live = ModelRequest(messages=(*_SYS, _msg("user", "Explain caching.")))
    turn = await complete(active, live)
    stamp_request_identity(turn.message, active, live)
    assert turn.message.meta.cache_routing == active.cache_route_key

    if cache_reload is not None:
        overrides = {"prompt_cache_key": "reloaded-key"}
        params = overrides if cache_reload == "request_params" else {"extra_body": overrides}
        config = model_cfg.model_copy(
            update={"extra_kwargs": {**(model_cfg.extra_kwargs or {}), "request_params": params}},
        )
        reloaded = make_codex(exec_id, respond, config)
        assert active.cache_route_key != reloaded.cache_route_key
        live_prefix = replace(live, messages=(*live.messages, turn.message))
        runs = [_completed_run("r1", messages=[live.messages[1], turn.message])]
        queued = SummaryFork(RequestSizer(reloaded, "codex"), live_prefix, 200_000, 8_192, False)
        summarizer = _summarizer(reloaded, sid="sess-codex")
        state = ChunkState(summarizer.model, fork=queued, fork_only=True)
        with capture_logs() as logs:
            assert await summarize_chunk(summarizer, None, runs, state=state) is None
        assert len(recorded) == 1
        assert any(log.get("fork_skip_reason") == "routing_key_mismatch" for log in logs)
        return

    fork = SummaryFork(
        RequestSizer(active, "codex"),
        replace(live, messages=(*live.messages, turn.message)),
        200_000,
        8_192,
        False,
    )
    summarizer = _summarizer(unbound, sid="sess-codex")
    summary, _ = await summarize_runs(
        summarizer,
        None,
        [_completed_run("r1", messages=[live.messages[1], turn.message])],
        fork=fork,
    )
    assert (summary, unbound_bodies) == ("Codex forked summary", [])
    (live_h, live_b), (fork_h, fork_b) = recorded
    assert fork_b["prompt_cache_key"] == live_b["prompt_cache_key"]
    assert fork_b["prompt_cache_key"]
    assert fork_h.get("session_id") == live_h.get("session_id")
    assert fork_h.get("session_id")


@pytest.mark.asyncio
async def test_wire_gemini_mid_turn_fork_preserves_tools_and_function_response_order(tmp_path: Path) -> None:
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        cand = {
            "content": {"role": "model", "parts": [{"text": "Gemini mid-turn summary"}]},
            "finishReason": "STOP",
        }
        meta = {
            "promptTokenCount": 800,
            "cachedContentTokenCount": 600,
            "candidatesTokenCount": 20,
            "totalTokenCount": 820,
        }
        return streamed_reply({"candidates": [cand], "usageMetadata": meta})

    cfg = {"provider": "google", "id": "gemini-3.1-pro-preview", "api_key": "test-key"}
    model = pipeline_provider(build_gemini_adapter(cfg, tmp_path, respond))
    w_params = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    weather_tool = ToolSpec(name="get_weather", description="Get weather", parameters=w_params, strict=None)
    goal = Message(
        role="user",
        content=render_transient_context(["Goal: Check today's weather."]),
        is_turn_context=True,
        ephemeral=True,
    )
    prefix = ModelRequest(messages=(*_SYS, goal, _msg("user", "Weather in Paris?")), tools=(weather_tool,))
    await complete(model, prefix)
    call_msg = Message(
        role="assistant",
        content=None,
        tool_calls=[tool_call("get_weather", "call_1", city="Paris")],
        created_at=int(time.time()),
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=600, output_tokens=15)),
        meta=MessageMeta(model=ModelProvenance(model.identity.id, model.identity.provider)),
    )
    stamp_request_identity(call_msg, model, prefix)
    tool_msg = Message(role="tool", content="Sunny 22C", tool_call_id="call_1", tool_name="get_weather")

    unsent = Message(role="user", content="Temporary notice not yet seen", ephemeral=True)
    summary = await _wire_fork(
        model,
        "google",
        replace(prefix, messages=(*prefix.messages, call_msg, unsent, tool_msg)),
        mid_turn=True,
        reserve=8_192,
    )
    assert summary == "Gemini mid-turn summary"
    previous, fork_body = bodies
    assert fork_body["contents"][: len(previous["contents"])] == previous["contents"]
    assert "Goal: Check today's weather." in json.dumps(fork_body["contents"])
    assert "Temporary notice not yet seen" not in json.dumps(fork_body["contents"])
    assert "Goal instructions, goal authority, and continuation reminders" in json.dumps(fork_body["contents"])
    assert fork_body["tools"][0]["functionDeclarations"][0]["name"] == "get_weather"
    assert (fork_body.get("generationConfig") or {}).get("responseMimeType") != "application/json"
    last = fork_body["contents"][-1]
    assert (last["role"], "text" in last["parts"][0], "functionResponse" in last["parts"][-1]) == ("user", True, True)


@pytest.mark.asyncio
async def test_wire_openai_responses_stored_pre_reply_fork_preserves_portable_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bodies: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        n = len(bodies)
        text = "Stored answer" if n == 1 else "Responses portable fork summary"
        return _responses_sse(n, text, input_tokens=6_000)

    model = pipeline_provider(
        openai_family_adapter(
            {
                "provider": "openai",
                "id": "gpt-5.4",
                "extra_kwargs": {"api_key": "test-key", "store": True},
            },
            tmp_path,
            respond,
        ),
    )
    live = ModelRequest(messages=(*_SYS, _msg("user", "Remember alpha.")), portable_replay=True)
    turn1 = await complete(model, live)
    stamp_request_identity(turn1.message, model, live)
    assert (turn1.message.provider_data or {}).get("response_id") == "resp_1"
    assert (turn1.message.provider_data or {}).get("mindroom_response_stored") is True

    comp = CompactionConfig(enabled=True, reserve_tokens=1_000, replay_window_tokens=10_000, threshold_tokens=5_000)
    models = {
        "default": ModelConfig(
            provider="openai",
            id="gpt-5.4",
            context_window=100_000,
            extra_kwargs={"store": True},
        ),
    }
    config, paths = _make_config(tmp_path / "cfg", defaults_compaction=comp, models=models)
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    seed_session(
        storage,
        _session("sess-resp", runs=[_completed_run("r1", messages=[live.messages[1], turn1.message])]),
    )
    xml_calls = SummaryCalls()
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_calls)
    install_model_providers(monkeypatch, {"default": ScriptedModel([], identity=model.identity)})
    frame = RequestFrame(ModelRequest(messages=()), _SYS, TurnMessages(prompt=_msg("user", "Turn 2")))
    prepared = await prepare_scope_history(
        sizer=RequestSizer(model, "openai"),
        frame=frame,
        resolved_inputs=_inputs(config),
        runtime_paths=paths,
        config=config,
        scope_context=_scope_ctx(storage, "sess-resp", config, paths),
        compaction_lifecycle=RecordingCompactionLifecycle(),
        pipeline_timing=None,
        allow_native_compaction=False,
    )

    assert (prepared.compaction_reply_outcome, xml_calls.inputs, len(bodies)) == ("success", [], 2)
    fork_body = bodies[1]
    assert "previous_response_id" not in fork_body
    serialized_input = json.dumps(fork_body["input"])
    assert "Remember alpha." in serialized_input
    assert "Stored answer" in serialized_input
    remembered = lookup_fork_frame((storage.path, TEST_AGENT_SCOPE.key, "sess-resp"))
    assert remembered is not None
    assert remembered[0].portable_replay is True


# ---------------------------------------------------------------------------
# Entrypoint integration tests: pre-reply auto, live /compact, mid-turn
# ---------------------------------------------------------------------------


async def _run_pre_reply(
    tmp_path: Path,
    mp: pytest.MonkeyPatch,
    active: ModelProvider,
    run: RunRecord,
    sid: str,
    xml_calls: SummaryCalls,
    comp_model: str | None = None,
) -> tuple[Any, Any, list[dict[str, Any]]]:
    config, paths, storage = _fork_config(
        tmp_path,
        reserve_tokens=1_000,
        replay_window_tokens=10_000,
        threshold_tokens=5_000,
    )
    mp.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_calls)
    _install_default(mp, active, other=summary_model(model_id="other-model", provider="openai"))
    seed_session(storage, _session(sid, runs=[run]))
    frame = RequestFrame(ModelRequest(messages=(), tools=(_TOOL,)), _SYS, TurnMessages(prompt=_msg("user", "Turn 2")))
    with capture_logs() as logs:
        prepared = await prepare_scope_history(
            sizer=RequestSizer(active, "openai"),
            frame=frame,
            resolved_inputs=_inputs(config, compaction_model=comp_model),
            runtime_paths=paths,
            config=config,
            scope_context=_scope_ctx(storage, sid, config, paths),
            compaction_lifecycle=RecordingCompactionLifecycle(),
            pipeline_timing=None,
            allow_native_compaction=False,
        )
    return prepared, storage, logs


@pytest.mark.asyncio
async def test_pre_reply_auto_compaction_fork_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fork_usage = MessageMetrics(tokens=TokenCounts(input_tokens=6_200, output_tokens=40, cache_read_tokens=5_900))
    turn = summary_turn(formatted_summary("Pre-reply fork summary"), usage=fork_usage)
    active, xml_calls = ScriptedModel([[UsageReported(fork_usage), turn]]), SummaryCalls()
    run = _warm_run(active, ModelRequest(messages=(), tools=(_TOOL,)), 6_000)
    prepared, storage, logs = await _run_pre_reply(tmp_path, monkeypatch, active, run, "sess-warm", xml_calls)
    assert (prepared.compaction_reply_outcome, xml_calls.inputs, len(active.requests)) == ("success", [], 1)
    assert active.requests[0].tools == (_TOOL,)
    assert all("Turn 2" not in str(m.content) for m in active.requests[0].messages)
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-warm")[-1].summary == formatted_summary(
        "Pre-reply fork summary",
    )
    assert any(entry.get("compaction_strategy") == "fork" and entry.get("cache_read_tokens") == 5_900 for entry in logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_pre_reply_claude_code_uses_the_live_process_or_falls_back_to_xml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
) -> None:
    summary = formatted_summary("Summary from the parked process")
    cli = fake_cli(
        tmp_path / "fake",
        {
            "turns": [
                text_turn("Stored answer", usage={"cache_creation_input_tokens": 6_000}),
                text_turn(summary, usage={"cache_read_input_tokens": 6_000}),
            ],
        },
    )
    model = pipeline_provider(cli.provider(execution_identity=CONVERSATION))
    base = ModelRequest(messages=(*_SYS, _msg("user", "First request")), tools=(_TOOL,))
    xml = SummaryCalls(summary=formatted_summary("Cold XML result"))
    async with temporary_storage_live_sessions(cli.storage_root):
        if live:
            prior = await complete(model, base)
        else:
            # Complete the identical request elsewhere so no matching process is available on this route.
            other = pipeline_provider(cli.provider())
            prior = await complete(other, base)
        stamp_request_identity(prior.message, model, base)
        run = _completed_run("r1", messages=[base.messages[-1], prior.message])
        prepared, storage, logs = await _run_pre_reply(tmp_path, monkeypatch, model, run, "claude-pre-reply", xml)
    rows = summary_rows_of(storage, TEST_AGENT_SCOPE.key, "claude-pre-reply")
    assert prepared.compaction_reply_outcome == "success"
    assert len(cli.events("spawn")) == 1
    if live:
        assert not xml.inputs
        assert [row.summary for row in rows] == [summary]
        assert any(log["event"] == "Compaction fork completed" and log["cache_read_tokens"] == 6_000 for log in logs)
        directive = cli.events("user")[1]["content"][0]["text"]
        assert "CONTEXT COMPACTION" in directive
        assert "Turn 2" not in directive
    else:
        assert len(xml.inputs) == 1
        assert [row.summary for row in rows] == [formatted_summary("Cold XML result")]
        assert any(
            log.get("fork_skip_reason") == "no_matching_live_session" and log.get("compaction_strategy") == "xml"
            for log in logs
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("other_parked", [False, True], ids=["other-active", "other-parked"])
async def test_timed_out_claude_code_fork_leaves_its_slot_to_the_real_xml_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    other_parked: bool,
) -> None:
    monkeypatch.setattr(SESSIONS, "max_processes", 2)
    other = fake_cli(tmp_path / "other", {"turns": [text_turn("Unrelated reply.")]})
    xml_summary = formatted_summary("Summary of the XML history")
    cli = fake_cli(
        tmp_path / "fork",
        {"turns": [text_turn("Stored answer", usage={"cache_creation_input_tokens": 6_000}), [{"wait": True}]]},
        {"turns": [text_turn(xml_summary)]},
    )
    model = cli.provider(execution_identity=CONVERSATION)
    base = ModelRequest(messages=(*_SYS, _msg("user", "First request")), tools=(_TOOL,))
    closing, release, xml_starting = asyncio.Event(), asyncio.Event(), asyncio.Event()
    close, start = ClaudeProcess.close, SESSIONS.start

    async with temporary_storage_live_sessions(other.storage_root), temporary_storage_live_sessions(cli.storage_root):
        await complete(other.provider(execution_identity=CONVERSATION), base)
        [(other_key, other_session)] = SESSIONS.resting.items()
        if not other_parked:
            assert SESSIONS.claim(other_key) is other_session
        parked = SESSIONS.resting.copy()
        prior = (await complete(model, base)).message
        [candidate] = set(SESSIONS.resting.values()) - {other_session}
        stamp_request_identity(prior, model, base)
        run = _completed_run("r1", messages=[base.messages[-1], prior])
        summarizer = _summarizer(model, timeout_s=2)
        fork = SummaryFork(
            RequestSizer(model, "claude_code"),
            replace(base, messages=(*base.messages, prior)),
            100_000,
            4_096,
            False,
        )

        async def hold_fork_close(process: ClaudeProcess) -> None:
            if process is candidate.process:
                closing.set()
                await release.wait()
            await close(process)

        async def observe_xml_start(**kwargs: Any) -> LiveSession:  # noqa: ANN401 - forward SDK launch options
            xml_starting.set()
            return await start(**kwargs)

        monkeypatch.setattr(ClaudeProcess, "close", hold_fork_close)
        monkeypatch.setattr(SESSIONS, "start", observe_xml_start)
        with capture_logs() as logs:
            async with asyncio.timeout(10), asyncio.TaskGroup() as tasks:
                try:
                    summary = tasks.create_task(
                        summarize_chunk(summarizer, None, [run], state=ChunkState(summarizer.model, fork=fork)),
                    )
                    await closing.wait()
                    await xml_starting.wait()
                    assert not summary.done()
                    assert (len(cli.events("spawn")), SESSIONS.resting, SESSIONS._slots) == (1, parked, 2)
                finally:
                    release.set()
        assert SESSIONS.resting == parked

    assert SESSIONS._slots == 0
    chunk = summary.result()
    assert chunk is not None
    assert chunk.summary == xml_summary
    assert any(log.get("fork_fallback_reason") == "timeout" and log.get("compaction_strategy") == "xml" for log in logs)
    _, directive, xml = cli.events("user")
    assert "CONTEXT COMPACTION" in directive["content"][0]["text"]
    assert "Stored answer" in xml["content"][0]["text"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "expected"),
    [("stale", "cache_cold"), ("redacted", "prefix_mismatch"), ("different_model", "different_model")],
)
async def test_pre_reply_auto_compaction_fork_fallbacks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    expected: str,
) -> None:
    active, xml_calls = ScriptedModel([]), SummaryCalls(summary=formatted_summary(f"xml-{case}"))
    ts = int(time.time()) - 400 if case == "stale" else int(time.time())
    run = _warm_run(active, ModelRequest(messages=(), tools=(_TOOL,)), 6_000, ts, f"r-{case}")
    if case == "redacted":
        run = replace(run, messages=[replace(run.messages[0], content="edited " * 4_000), run.messages[1]])
    comp_model = "other" if case == "different_model" else None
    prepared, _, logs = await _run_pre_reply(tmp_path, monkeypatch, active, run, f"sess-{case}", xml_calls, comp_model)
    assert (prepared.compaction_reply_outcome, len(xml_calls.inputs), active.requests) == ("success", 1, [])
    assert any(entry.get("fork_skip_reason") == expected for entry in logs)


@pytest.mark.asyncio
async def test_pre_reply_auto_compaction_skips_fork_for_different_requester_routing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    alice_model = ScriptedModel(
        [answer("Alice answer", metrics=usage(6_000, 20))],
        model_params={"prompt_cache_key": "cache-alice", "session_id": "sess-alice"},
    )
    bob_model = ScriptedModel([], model_params={"prompt_cache_key": "cache-bob", "session_id": "sess-bob"})
    search_tool = ToolFunction(
        name="search",
        description="Search",
        parameters={"type": "object"},
        entrypoint=lambda: "",
    )
    alice_spec = AgentSpec(
        id="test_agent",
        name="test_agent",
        model=alice_model,
        system_messages=_SYS,
        toolkits=(AdaptedToolkit(name="search_kit", functions=(search_tool,), instructions=None),),
    )
    # Bob cannot reuse Alice's usage anchor, so the replay estimate must itself reach the threshold.
    turn = TurnMessages(prompt=_msg("user", "Alice prompt " * 4_000))
    req = build_request(summary=None, history=[], turn=turn, media=MediaInputs())
    events = run_agent(
        alice_spec,
        req,
        ctx=RunContext(run_id=str(uuid4()), session=UnstoredSession("sess-shared-pre-reply")),
        persist=None,
        request_template=ModelRequest(messages=()),
    )
    finished = [event async for event in events][-1]
    assert isinstance(finished, RunFinished)
    assert isinstance(finished.record, RunRecord)
    alice_answer = finished.record.messages[-1]
    assert alice_answer.meta.cache_routing == alice_model.cache_route_key

    stored_run = _completed_run("r-alice", messages=[turn.prompt, alice_answer])
    xml_calls = SummaryCalls(summary=formatted_summary("xml-for-bob-pre-reply"))
    prepared, storage, logs = await _run_pre_reply(
        tmp_path,
        monkeypatch,
        bob_model,
        stored_run,
        "sess-shared-pre-reply",
        xml_calls,
    )
    assert (prepared.compaction_reply_outcome, len(xml_calls.inputs), bob_model.requests) == ("success", 1, [])
    assert any(entry.get("fork_skip_reason") == "routing_key_mismatch" for entry in logs)
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-shared-pre-reply")[-1].summary == formatted_summary(
        "xml-for-bob-pre-reply",
    )


@pytest.mark.asyncio
async def test_live_compact_scope_now_warm_hit_and_cold_or_drifted_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths, storage = _fork_config(tmp_path, reserve_tokens=1_000, replay_window_tokens=20_000)
    template, inputs = ModelRequest(messages=()), _inputs(config)

    async def compact_live(
        sid: str,
        model: ScriptedModel,
        xml_calls: SummaryCalls,
        remembered: tuple[Message, ...] | None,
        focus: str | None = None,
    ) -> bool:
        _clear_fork_frames()
        monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_calls)
        _install_default(monkeypatch, model)
        seed_session(storage, _session(sid, runs=[_warm_run(model, template, 4_000, run_id=f"r-{sid}")]))
        sess = storage.load_session(sid)
        assert sess is not None
        set_force_compaction(storage, session=sess, forced=True, focus=focus)
        if remembered is not None:
            remember_fork_frame((storage.path, TEST_AGENT_SCOPE.key, sid), template, remembered)
        ctx = _scope_ctx(storage, sid, config, paths)
        return await compact_scope_now(ctx, inputs, lambda: model, RecordingCompactionLifecycle(), config, paths)

    active, xml_calls = ScriptedModel([summary_steps(formatted_summary("Live /compact fork summary"))]), SummaryCalls()
    assert await compact_live("sess-live", active, xml_calls, _SYS) is False
    assert (xml_calls.inputs, len(active.requests)) == ([], 1)
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-live")[-1].summary == formatted_summary(
        "Live /compact fork summary",
    )
    assert read_scope_state(storage.load_session("sess-live")).force_compact_before_next_run is False

    for mode, remembered in [("cold", None), ("drifted", (_msg("system", "Drifted."),))]:
        model, xml_calls = ScriptedModel([]), SummaryCalls(summary=formatted_summary(f"xml-{mode}"))
        await compact_live(f"sess-live-{mode}", model, xml_calls, remembered)
        assert (len(xml_calls.inputs), model.requests) == (1, [])

    refusal = "## Sorry\nI will not write a summary."
    active = ScriptedModel([summary_steps(refusal)])
    xml_calls = SummaryCalls(summary=refusal)
    await compact_live("sess-live-refusal", active, xml_calls, _SYS, focus="Keep the decision")
    [fork] = active.requests
    [xml_prompt] = xml_calls.prompts
    for prompt in (fork.messages[-1].get_content_string(), xml_prompt):
        assert "<compaction_focus>\nKeep the decision\n</compaction_focus>" in prompt
        assert "Write the summary body in at most" in prompt
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-live-refusal") == []
    session = storage.load_session("sess-live-refusal")
    assert session is not None
    assert [run.run_id for run in session.runs] == ["r-sess-live-refusal"]


@pytest.mark.asyncio
async def test_live_compact_scope_now_skips_fork_for_different_requester_routing_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths, storage = _fork_config(tmp_path, reserve_tokens=1_000, replay_window_tokens=20_000)
    template, inputs = ModelRequest(messages=()), _inputs(config)
    alice_model = ScriptedModel([], model_params={"prompt_cache_key": "cache-alice", "session_id": "sess-alice"})
    bob_model = ScriptedModel([], model_params={"prompt_cache_key": "cache-bob", "session_id": "sess-bob"})

    # Alice's reply populates the session and remembered fork frame under Alice's cache routing key.
    seed_session(storage, _session("sess-shared", runs=[_warm_run(alice_model, template, 4_000, run_id="r-alice")]))
    sess = storage.load_session("sess-shared")
    assert sess is not None
    set_force_compaction(storage, session=sess, forced=True)
    remember_fork_frame((storage.path, TEST_AGENT_SCOPE.key, "sess-shared"), template, _SYS)

    # Bob triggers /compact with a different requester-derived (prompt_cache_key, session_id) -> falls back to XML.
    xml_calls = SummaryCalls(summary=formatted_summary("xml-for-bob"))
    monkeypatch.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_calls)
    _install_default(monkeypatch, bob_model)
    ctx = _scope_ctx(storage, "sess-shared", config, paths)
    with capture_logs() as logs:
        empty = await compact_scope_now(
            ctx,
            inputs,
            lambda: bob_model,
            RecordingCompactionLifecycle(),
            config,
            paths,
        )
    assert (empty, len(xml_calls.inputs), bob_model.requests) == (False, 1, [])
    assert any(entry.get("fork_skip_reason") == "routing_key_mismatch" for entry in logs)
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-shared")[-1].summary == formatted_summary("xml-for-bob")


@pytest.mark.asyncio
async def test_compact_scope_now_sizes_with_active_model_name_when_compaction_model_differs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config, paths, storage = _fork_config(tmp_path, reserve_tokens=1_000)
    template, inputs = ModelRequest(messages=()), _inputs(config, compaction_model="other")
    assert inputs.execution_plan.active_model_name == "default"
    assert inputs.execution_plan.compaction_model_name == "other"
    active = ScriptedModel([], identity=ModelIdentity(id="scripted-model", provider="openai"))
    summary_provider = ScriptedModel([], identity=ModelIdentity(id="other-model", provider="openai"))
    install_model_providers(monkeypatch, {"default": active, "other": summary_provider})
    monkeypatch.setattr(
        "mindroom.history.summarizer.generate_compaction_summary",
        SummaryCalls(summary=formatted_summary("xml")),
    )
    sizer_model_names: list[str] = []

    def spy_sizer(model: Any, cfg: Any, model_name: str) -> RequestSizer:  # noqa: ANN401
        sizer_model_names.append(model_name)
        return request_sizer(model, cfg, model_name)

    monkeypatch.setattr("mindroom.history.runtime.request_sizer", spy_sizer)
    seed_session(storage, _session("sess-alias", runs=[_warm_run(active, template, 4_000, run_id="r-alias")]))
    sess = storage.load_session("sess-alias")
    assert sess is not None
    set_force_compaction(storage, session=sess, forced=True)
    remember_fork_frame((storage.path, TEST_AGENT_SCOPE.key, "sess-alias"), template, _SYS)
    await compact_scope_now(
        _scope_ctx(storage, "sess-alias", config, paths),
        inputs,
        lambda: active,
        RecordingCompactionLifecycle(),
        config,
        paths,
    )
    assert sizer_model_names == ["default"]


def _probe_tool() -> str:
    """Return one large tool result."""
    return TOOL_RESULT


async def _run_mid_turn(
    mp: pytest.MonkeyPatch,
    env: tuple[Any, Any, Any],
    model: ModelProvider,
    sid: str,
    *,
    scoped: bool,
    xml_calls: SummaryCalls | None = None,
    tools: list[Any] | None = None,
    media: MediaInputs | None = None,
    request_template: ModelRequest | None = None,
    manual: bool = False,
    real_identity: ToolExecutionIdentity | None = None,
) -> RunRecord:
    config, paths, store = env
    storage = store if scoped else None
    if real_identity is not None:
        assert xml_calls is None
    elif xml_calls is None:
        install_model_providers(mp, {"default": model})
    else:
        mp.setattr("mindroom.history.summarizer.generate_compaction_summary", xml_calls)
        _install_default(mp, model)
    session = (storage.load_session(sid) if storage else None) or new_scope_session(
        session_id=sid,
        scope=TEST_AGENT_SCOPE,
    )
    settings = config.resolve_scope("test_agent").history_settings
    history = (
        scope_history_messages(
            session.runs,
            scope=TEST_AGENT_SCOPE,
            num_history_runs=None,
            num_history_messages=None,
            max_tool_calls_from_history=None,
        )
        if scoped
        else []
    )
    turn = TurnMessages(prompt=_msg("user", "Do the work"))
    run_store = RunStorage(store=storage, session=session, scope=TEST_AGENT_SCOPE) if storage else None
    replay = configured_replay_plan(history_settings=settings, estimated_tokens=0) if scoped else None
    hook = mid_turn_compaction_hook(
        config=config,
        runtime_paths=paths,
        scope=TEST_AGENT_SCOPE,
        model_name="default",
        model=model,
        history_settings=settings,
        storage=run_store,
        replay_plan=replay,
        prompt_id=turn.prompt.id,
        execution_identity=real_identity,
        lifecycle=RecordingCompactionLifecycle(),
        turn_recorder=None,
    )
    funcs = tuple(
        ToolFunction(
            name=fn.__name__,
            description=fn.__doc__,
            parameters={"type": "object", "properties": {}},
            entrypoint=fn,
        )
        for fn in (tools or [_probe_tool])
    )
    toolkit = AdaptedToolkit(name="probes", functions=funcs, instructions=None)
    toolkits = (toolkit,)
    if manual:
        identity = ToolExecutionIdentity(
            "matrix",
            "test_agent",
            "@tester:example.org",
            "!r:example.org",
            "$t",
            "$t",
            sid,
        )
        toolkits += (adapt_toolkit(CompactContextTools("test_agent", config, paths, identity)),)
    spec = AgentSpec(id="test_agent", name="test_agent", model=model, system_messages=_SYS, toolkits=toolkits)
    req = build_request(
        summary=session.summary if scoped else None,
        history=history,
        turn=turn,
        media=media or MediaInputs(),
    )
    persist = persist_to(storage, session) if storage else None
    events = run_agent(
        spec,
        req,
        ctx=RunContext(run_id=str(uuid4()), session=UnstoredSession(sid)),
        hooks=LoopHooks(before_request=(hook,)),
        persist=persist,
        request_template=request_template or ModelRequest(messages=()),
    )
    finished = [event async for event in events][-1]
    assert isinstance(finished, RunFinished)
    assert isinstance(finished.record, RunRecord)
    return finished.record


@pytest.mark.asyncio
async def test_mid_turn_claude_code_fork_commits_the_process_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500)

    def lookup_for_fold() -> str:
        """Return a large marker inventory."""
        return TOOL_RESULT

    summary = formatted_summary("Summary of a completed lookup")
    cli = fake_cli(
        tmp_path / "fake",
        {
            "turns": [
                [
                    {
                        "tools": [{"name": "lookup_for_fold", "id": "toolu_a", "input": {}}],
                        "usage": {"cache_creation_input_tokens": 1_800},
                    },
                    {"text": summary, "usage": {"cache_read_input_tokens": 1_800}},
                ],
            ],
        },
        {"turns": [text_turn("All finished.")]},
    )
    active = pipeline_provider(cli.provider(execution_identity=CONVERSATION))
    xml_calls = SummaryCalls()
    async with temporary_storage_live_sessions(cli.storage_root):
        with capture_logs() as logs:
            record = await _run_mid_turn(
                monkeypatch,
                env,
                active,
                "claude-mid-turn",
                scoped=True,
                xml_calls=xml_calls,
                tools=[lookup_for_fold],
            )
    assert record.content == "All finished."
    assert xml_calls.inputs == []
    rows = summary_rows_of(env[2], TEST_AGENT_SCOPE.key, "claude-mid-turn")
    assert [row.summary for row in rows] == [summary]
    assert any(log["event"] == "Compaction fork completed" and log["cache_read_tokens"] == 1_800 for log in logs)
    _, directive, rebuilt = (entry["content"][0]["text"] for entry in cli.events("user"))
    assert "CONTEXT COMPACTION" in directive
    assert summary in rebuilt
    assert len(cli.events("spawn")) == 2


@pytest.mark.asyncio
async def test_mid_turn_scoped_and_run_local_fork_compaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500)
    storage = env[2]

    # 1. Scoped mid-turn: Fold 1 and Fold 2 both exceed replay limit (2k) while fitting 100k -> both fork cache-warm.
    xml_calls = SummaryCalls()
    scoped_turns = [
        [*calls(tool_call("_probe_tool", "c1"), metrics=usage(1_800, 20))],
        summary_steps(formatted_summary("Fold 1 forked summary")),
        [*calls(tool_call("_probe_tool", "c2"), metrics=usage(1_800, 20))],
        summary_steps(formatted_summary("Fold 2 forked summary")),
        [*answer("All finished", metrics=usage(400, 10))],
    ]
    model = ScriptedModel(scoped_turns)
    record = await _run_mid_turn(monkeypatch, env, model, "sess-mid-scoped", scoped=True, xml_calls=xml_calls)
    assert (record.content, xml_calls.inputs, len(model.requests)) == ("All finished", [], 5)
    for idx in (1, 3):
        assert model.requests[idx].tools
        assert is_transient_context(model.requests[idx].messages[-1].content)
    rows = [r.summary for r in summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-mid-scoped")]
    assert rows == [formatted_summary("Fold 1 forked summary"), formatted_summary("Fold 2 forked summary")]
    assert lookup_fork_frame((storage.path, TEST_AGENT_SCOPE.key, "sess-mid-scoped")) is not None

    # 2. Scoped basis mismatch: concurrent run lands in storage during tool call -> skips fork, falls back to XML.
    xml_calls = SummaryCalls(summary=formatted_summary("xml-after-mismatch"))
    seed_session(storage, _session("sess-mismatch", runs=[_completed_run("r-old")]))
    mismatch = ScriptedModel(
        [
            [*calls(tool_call("probe_concurrent", "c3"), metrics=usage(1_800, 20))],
            [*answer("OK", metrics=usage(400, 10))],
        ],
    )

    def probe_concurrent() -> str:
        """Return a large result while another run lands in storage."""
        current = storage.load_session("sess-mismatch")
        assert current is not None
        storage.save_run(current, _completed_run("r-concurrent"), record_usage=False)
        return TOOL_RESULT

    with capture_logs() as logs:
        await _run_mid_turn(
            monkeypatch,
            env,
            mismatch,
            "sess-mismatch",
            scoped=True,
            xml_calls=xml_calls,
            tools=[probe_concurrent],
        )
    assert (len(xml_calls.inputs), len(mismatch.requests)) == (1, 2)
    assert any(entry.get("fork_skip_reason") == "fold_basis_mismatch" for entry in logs)

    # 3. Run-local mid-turn fork hit.
    xml_calls = SummaryCalls()
    local_turns = [
        [*calls(tool_call("_probe_tool", "c1"), metrics=usage(1_800, 20))],
        summary_steps(formatted_summary("Run-local forked summary")),
        [*answer("Local done", metrics=usage(400, 10))],
    ]
    local_model = ScriptedModel(local_turns)
    local_rec = await _run_mid_turn(monkeypatch, env, local_model, "sess-local", scoped=False, xml_calls=xml_calls)
    assert (local_rec.content, xml_calls.inputs, len(local_model.requests)) == ("Local done", [], 3)
    assert is_transient_context(local_model.requests[1].messages[-1].content)
    assert any(
        is_compaction_summary(m) and "Run-local forked summary" in str(m.content)
        for m in local_model.requests[2].messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("refusal", "xml_summary", "xml_succeeds"),
    [
        pytest.param(
            "## Sorry\nI cannot summarize.\n```sh\n# comment\necho no\n```",
            "## Ziel:\nArbeit fortsetzen.\n## Sonstiges\nNone.\n```text\nBeispiel\n```",
            True,
            id="fenced-refusal-localized-recovery",
        ),
        pytest.param("I will not summarize.", "## Sorry\nI will not summarize.", False, id="single-heading-xml"),
        pytest.param(
            "```markdown\n## Goal\nExample only.\n## Progress\nNone.\n```\n"
            "I cannot summarize.\n```text\nAnother example.\n```",
            "I will not summarize.",
            False,
            id="separate-fenced-examples",
        ),
        pytest.param(
            "## Goal\nFinish the task.\n## Next Steps\n## Progress",
            "##\nFinish the task.\n##\nNone.",
            False,
            id="empty-and-bare-headings",
        ),
        pytest.param(
            "## Goal\n\n---\n\n## Progress\n\n---",
            "## Goal\n\n- Collect the sample.\n\n## Progress\n\n-\n\n```text\n\n```",
            False,
            id="decorative-and-empty-bodies",
        ),
    ],
)
async def test_mid_turn_fork_refusal_is_not_stored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    refusal: str,
    xml_summary: str,
    *,
    xml_succeeds: bool,
) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500)
    model = ScriptedModel(
        [
            calls(tool_call("_probe_tool", "c1"), metrics=usage(1_800, 20)),
            answer(refusal),
            answer(f"````markdown\n{xml_summary}\n````" if xml_succeeds else xml_summary),
            answer("All finished", metrics=usage(400, 10)),
        ],
    )

    with capture_logs() as logs:
        record = await _run_mid_turn(monkeypatch, env, model, "sess-refusal", scoped=True)

    error = "The compaction response must contain at least two populated Markdown sections."
    assert sum(entry.get("error") == error for entry in logs) == (1 if xml_succeeds else 2)

    _, fork, xml, resumed = model.requests
    assert "CONTEXT COMPACTION" in fork.messages[-1].get_content_string()
    correction = "The previous response missed the requested format."
    assert correction not in fork.messages[-1].get_content_string()
    assert correction in xml.messages[0].get_content_string()
    assert all(refusal not in message.get_content_string() for message in xml.messages)
    assert "<new_conversation>" in xml.messages[-1].get_content_string()
    assert not xml.tools
    assert record.content == "All finished"
    rows = summary_rows_of(env[2], TEST_AGENT_SCOPE.key, "sess-refusal")
    assert [row.summary for row in rows] == ([xml_summary] if xml_succeeds else [])
    assert any(is_compaction_summary(m) for m in resumed.messages) is xml_succeeds
    assert any(m.tool_call_id == "c1" for m in resumed.messages) is not xml_succeeds
    assert any(m.tool_call_id == "c1" for m in record.messages) is not xml_succeeds


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", COMPACTION_SUMMARY_PROMPT], ids=["replacement", "extension"])
async def test_mid_turn_fork_accepts_an_authored_summary_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500)
    env[0].prompts["COMPACTION_SUMMARY_PROMPT"] = prefix + "\nSummarize in one sentence without headings."
    summary = "The probe ran, and the work can continue."
    model = ScriptedModel(
        [
            calls(tool_call("_probe_tool", "c1"), metrics=usage(1_800, 20)),
            answer(summary),
            answer("All finished", metrics=usage(400, 10)),
        ],
    )

    record = await _run_mid_turn(monkeypatch, env, model, "sess-authored", scoped=True)

    assert record.content == "All finished"
    assert [row.summary for row in summary_rows_of(env[2], TEST_AGENT_SCOPE.key, "sess-authored")] == [summary]


@pytest.mark.asyncio
async def test_mid_turn_fork_with_inline_media_does_not_retry_media_dropped_on_context_window_exceeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=6_000)
    storage = env[2]
    xml_calls = SummaryCalls(summary=formatted_summary("xml-after-media-cwe"))
    inner = ScriptedModel(
        [
            [*calls(tool_call("_probe_tool", "c1"), metrics=usage(5_200, 20))],
            [_raise_step(ContextWindowExceeded("prompt too long", provider="Synthetic", status_code=400))],
            answer("Finished after XML fallback", metrics=usage(400, 10)),
        ],
    )
    active = pipeline_provider(inner)
    chart = Image(id="att_chart", content=b"PNG-chart-bytes", mime_type="image/png")
    record = await _run_mid_turn(
        monkeypatch,
        env,
        active,
        "sess-mid-media-cwe",
        scoped=True,
        xml_calls=xml_calls,
        media=MediaInputs(images=[chart]),
    )
    fork_requests = [req for req in inner.requests if req.overrides.transient_retries == "caller"]
    assert len(fork_requests) == 1
    assert any(message.images for message in fork_requests[0].messages)
    assert (len(inner.requests), len(xml_calls.inputs), record.content) == (3, 1, "Finished after XML fallback")
    assert summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-mid-media-cwe")[-1].summary == formatted_summary(
        "xml-after-media-cwe",
    )


@pytest.mark.asyncio
async def test_mid_turn_run_local_oversized_fork_falls_back_to_xml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500)
    xml_calls = SummaryCalls(summary=formatted_summary("Concise XML summary"))
    model = ScriptedModel(
        [
            [*calls(tool_call("_probe_tool", "c1"), metrics=usage(1_800, 20))],
            summary_steps(formatted_summary("word " * 2_000)),
            [*answer("Recovered concisely", metrics=usage(400, 10))],
        ],
    )
    with capture_logs() as logs:
        record = await _run_mid_turn(monkeypatch, env, model, "sess-local-oversized", scoped=False, xml_calls=xml_calls)

    assert (record.content, len(xml_calls.inputs), len(model.requests)) == ("Recovered concisely", 1, 3)
    assert any(entry.get("fork_fallback_reason") == "exceeds_max_summary_tokens" for entry in logs)
    assert any(is_compaction_summary(m) and "Concise XML summary" in str(m.content) for m in model.requests[2].messages)


# ---------------------------------------------------------------------------
# Fallback matrix, usage warning & fatal error propagation tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("alias", ["backup", "default"], ids=["distinct-alias", "bound-alias"])
async def test_promoted_fallback_uses_its_own_provider_even_with_a_warm_fork(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
) -> None:
    config, paths, _ = _fork_config(tmp_path, model="other", reserve_tokens=500)
    config.models["backup"] = config.models["default"].model_copy()
    assert config.defaults.compaction is not None
    config.models["other"].fallbacks = [alias]
    active = ScriptedModel([summary_steps(formatted_summary("Active fork summary"))])
    backup = summary_model(
        formatted_summary("Backup XML summary"),
        model_id=active.identity.id,
        provider=active.identity.provider,
    )
    install_model_providers(monkeypatch, {"default": active, "backup": backup})
    inputs = _inputs(config)
    summarizer = load_summarizer(
        inputs.execution_plan,
        inputs.history_settings,
        config=config,
        runtime_paths=paths,
        session_id="session-1",
        scope=TEST_AGENT_SCOPE,
        active_model=active,
        on_usage=None,
    )
    run = _warm_run(active, ModelRequest(messages=()), 1_000)
    fork = SummaryFork(
        RequestSizer(active, "openai"),
        ModelRequest(messages=(*_SYS, *run.messages)),
        100_000,
        4_096,
        False,
    )
    assert _gate(fork, now=time.time())[1] is None

    summary, served = await summarize_runs(summarizer, None, [run], fork=fork)

    assert served == alias
    if alias == "backup":
        assert not active.requests
        [request] = backup.requests
        assert "<new_conversation>" in request.messages[-1].get_content_string()
        assert summary == formatted_summary("Backup XML summary")
    else:
        assert not backup.requests
        [request] = active.requests
        assert is_transient_context(request.messages[-1].content)
        assert summary == formatted_summary("Active fork summary")


def _fork_case(
    steps: list[Any],
    xml_primary: ScriptedModel,
    *,
    xml_fallback: ScriptedModel | None = None,
    on_usage: Any = None,  # noqa: ANN401
    timeout_s: float = 10.0,
) -> tuple[ScriptedModel, Summarizer, SummaryFork, list[RunRecord]]:
    fork_model = ScriptedModel([steps], identity=_ID)
    run = _warm_run(fork_model, ModelRequest(messages=()), 1_000)
    fork = SummaryFork(
        RequestSizer(fork_model, "openai"),
        ModelRequest(messages=(*_SYS, *run.messages)),
        100_000,
        4_096,
        False,
    )
    return (
        fork_model,
        _summarizer(xml_primary, fallback=xml_fallback, on_usage=on_usage, timeout_s=timeout_s),
        fork,
        [run],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fork_only", [True, False], ids=["idle", "run-local"])
async def test_no_replay_body_room_skips_the_fork_but_allows_run_local_xml(*, fork_only: bool) -> None:
    xml = summary_model("Run-local summary", model_id=_ID.id, provider=_ID.provider)
    fork_model, summarizer, fork, runs = _fork_case(summary_steps("Should not be sent"), xml)
    state = ChunkState(summarizer.model, fork=fork, fork_only=fork_only)
    wrapper = estimate_summary_text_tokens("", fork_model, upper_bound=True)
    summarize = partial(
        summarize_chunk,
        summarizer,
        None,
        runs,
        state=state,
        max_summary_tokens=wrapper,
        model=fork_model,
        xml_budget="each_chunk" if fork_only else "none",
    )
    if fork_only:
        with pytest.raises(SummaryBudgetExceededError, match="replay wrapper leaves no room"):
            await summarize()
        assert not xml.requests
    else:
        chunk = await summarize()
        assert chunk is not None
        assert chunk.summary == "Run-local summary"
        assert len(xml.requests) == 1
    assert not fork_model.requests


@pytest.mark.asyncio
async def test_optional_guidance_cannot_displace_a_warm_fork() -> None:
    xml = summary_model("Unneeded XML", model_id=_ID.id, provider=_ID.provider)
    fork_model, summarizer, fork, runs = _fork_case(summary_steps("Short fork summary"), xml)
    prepare = partial(prepare_fork_request, summary_model_identity=fork_model.identity)
    unguided, reason = prepare(fork, summary_prompt=summarizer.prompt)
    assert unguided is not None
    assert reason is None
    unguided_tokens = fork.sizer.size(unguided).tokens
    # Lower the fork window until the unguided request just fits.
    fork = next(
        candidate
        for window in range(1, fork.context_window + 1)
        if (candidate := replace(fork, context_window=window)).input_limit_tokens >= unguided_tokens
    )
    chunk = await summarize_chunk(
        summarizer,
        None,
        runs,
        state=ChunkState(summarizer.model, fork=fork),
        max_summary_tokens=estimate_summary_text_tokens("", fork_model, upper_bound=True) + 128,
        model=fork_model,
    )

    assert chunk is not None
    assert chunk.summary == "Short fork summary"
    [request] = fork_model.requests
    assert request.messages[:-1] == unguided.messages[:-1]
    assert request.messages[-1].content == unguided.messages[-1].content
    assert not xml.requests


@pytest.mark.asyncio
async def test_fork_fallback_to_primary_xml() -> None:
    recorded: list[tuple[ModelIdentity, MessageMetrics]] = []

    async def capture_usage(model_id: ModelIdentity, metrics: MessageMetrics, **_attempt_details: object) -> None:
        recorded.append((model_id, metrics))

    tc = tool_call("search", "call_1")
    billed = MessageMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=15, cache_read_tokens=900))
    tc_turn = TurnCompleted(
        message=Message(role="assistant", content="Text", tool_calls=[tc], metrics=billed),
        stop_reason="end",
    )
    cases: list[tuple[list[Any], str, str, int | None, Any]] = [
        ([UsageReported(billed), ToolCallReady(tc), tc_turn], "xml-tool", "tool_call", None, capture_usage),
        (summary_steps(summary_turn("truncated", stop_reason="output_limit")), "xml-out", "output_limit", None, None),
        (summary_steps(summary_turn("partial", stop_reason="incomplete")), "xml-partial", "incomplete", None, None),
        (
            [_raise_step(ContextWindowExceeded("too long", provider="openai"))],
            "xml-ctx",
            "context_window_exceeded",
            None,
            None,
        ),
        (summary_steps(formatted_summary("word " * 500)), "concise", "exceeds_max_summary_tokens", 80, None),
    ]
    for steps, expected_xml, expected_reason, max_tokens, on_usage in cases:
        xml_primary = summary_model(formatted_summary(expected_xml), model_id=_ID.id, provider=_ID.provider)
        fork_model, summarizer, fork, runs = _fork_case(steps, xml_primary, on_usage=on_usage)
        summarizer = replace(summarizer, prompt=COMPACTION_SUMMARY_PROMPT)
        with capture_logs() as logs:
            summary, _ = await summarize_runs(
                summarizer,
                None,
                runs,
                fork=fork,
                max_summary_tokens=max_tokens,
                model=fork_model,
            )
        assert (summary, len(xml_primary.requests)) == (formatted_summary(expected_xml), 1)
        assert xml_primary.requests[0].messages[0].content == summarizer.prompt
        assert any(entry.get("fork_fallback_reason") == expected_reason for entry in logs)

    assert (len(recorded), recorded[0][1].tokens.cache_read_tokens) == (1, 900)


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [True, False], ids=["hosted-work", "buffered-text"])
async def test_warm_fork_refusal_falls_back_only_before_committed_work(*, committed: bool) -> None:
    refusal = ModelSafeguardRefusal(provider=_ID.provider)
    xml_primary = summary_model("unused", model_id=_ID.id, provider=_ID.provider)
    xml_fallback = summary_model("fallback summary")
    first_event = StreamProgress(commits=True) if committed else TextDelta("discardable summary")
    fork_model, summarizer, fork, runs = _fork_case(
        [first_event, _raise_step(refusal)],
        xml_primary,
        xml_fallback=xml_fallback,
    )

    if committed:
        with pytest.raises(ModelSafeguardRefusal) as raised:
            await summarize_runs(summarizer, None, runs, fork=fork)
        assert raised.value is refusal
        assert not xml_fallback.requests
    else:
        assert await summarize_runs(summarizer, None, runs, fork=fork) == ("fallback summary", "fallback")
        assert len(xml_fallback.requests) == 1
    assert len(fork_model.requests) == 1
    assert not xml_primary.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stop_reason", "error"),
    [("output_limit", CompactionSummaryOutputLimitError), ("incomplete", CompactionSummaryIncompleteError)],
)
async def test_warm_fork_rejects_invalid_completion_without_fallback_after_committed_work(
    stop_reason: StopReason,
    error: type[Exception],
) -> None:
    xml_primary = summary_model("unused", model_id=_ID.id, provider=_ID.provider)
    xml_fallback = summary_model("fallback summary")
    fork_model, summarizer, fork, runs = _fork_case(
        [StreamProgress(commits=True), summary_turn("unfinished", stop_reason=stop_reason)],
        xml_primary,
        xml_fallback=xml_fallback,
    )

    with pytest.raises(error):
        await summarize_runs(summarizer, None, runs, fork=fork)

    assert len(fork_model.requests) == 1
    assert not xml_primary.requests
    assert not xml_fallback.requests


@pytest.mark.asyncio
async def test_fork_fallback_refusal_and_timeout_budget() -> None:
    refusal = ModelSafeguardRefusal(
        provider="anthropic",
        usage=MessageMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=5)),
    )

    # 1. ModelSafeguardRefusal WITH fallback -> jumps straight to fallback XML (never calls primary XML).
    xml_primary = summary_model("unused", model_id=_ID.id, provider=_ID.provider)
    xml_fallback = summary_model("xml-from-fallback", model_id="fallback-model", provider="openai")
    _, summarizer, fork, runs = _fork_case([_raise_step(refusal)], xml_primary, xml_fallback=xml_fallback)
    with capture_logs() as logs:
        summary, served = await summarize_runs(summarizer, None, runs, fork=fork)
    assert (summary, served, xml_primary.requests, len(xml_fallback.requests)) == (
        "xml-from-fallback",
        "fallback",
        [],
        1,
    )
    assert any(entry.get("fork_fallback_reason") == "safeguard_refusal" for entry in logs)

    # 2. ModelSafeguardRefusal WITHOUT fallback and fork timeout both bound XML fallback to max_attempts=1.
    for steps, timeout_s, expected_reason in [
        ([_raise_step(refusal)], 10.0, "safeguard_refusal"),
        ([Await(lambda: asyncio.sleep(0.05)), *summary_steps("late")], 0.01, "timeout"),
    ]:
        err = ProviderUnavailable("transient", provider="openai")
        xml_primary = summary_model(err, "no-retry", model_id=_ID.id, provider=_ID.provider)
        _, summarizer, fork, runs = _fork_case(steps, xml_primary, timeout_s=timeout_s)
        with capture_logs() as logs, pytest.raises(ProviderUnavailable):
            await summarize_runs(summarizer, None, runs, fork=fork)
        assert len(xml_primary.requests) == 1
        assert any(entry.get("fork_fallback_reason") == expected_reason for entry in logs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        AuthenticationFailed("bad key", provider="openai"),
        CodexIncludedUsageExhausted("Included usage exhausted", provider="codex"),
        ProviderError("no quota", provider="openai", code=QUOTA_EXHAUSTED),
        ModelSafeguardRefusal(provider="openai"),
    ],
    ids=["auth", "codex-exhausted", "quota", "refusal"],
)
async def test_warm_fork_pins_the_primary_and_uses_fallback_only_for_cold_xml(error: ProviderError) -> None:
    primary = summary_model(error, error, model_id=_ID.id, provider=_ID.provider, default=None)
    fallback = summary_model("Fallback summary", model_id="outer-fallback", provider="openai", default=None)
    chain = (ChainModel("fallback", None, lambda: fallback, "fork-outer-backup"),)
    wrapped = WrappedProvider(
        primary,
        partial(fallback_stream, model_name="primary", chain=chain, cooldown_key=f"fork-primary:{error}"),
    )
    run = _warm_run(primary, ModelRequest(messages=()), 1_000)
    fork = SummaryFork(
        RequestSizer(wrapped, "openai"),
        ModelRequest(messages=(*_SYS, *run.messages)),
        100_000,
        4_096,
        False,
    )
    summarizer = _summarizer(wrapped, fallback=fallback)

    assert await summarize_runs(summarizer, None, [run], fork=fork) == ("Fallback summary", "fallback")
    assert is_transient_context(primary.requests[0].messages[-1].content)
    [request] = fallback.requests
    assert "<new_conversation>" in request.messages[-1].get_content_string()
    assert not request.portable_replay  # Direct XML dispatch, not the primary model's provider fallback.
    assert len(primary.requests) == 1
    assert not primary.requests[0].overrides.allow_fallbacks
    assert not request.overrides.allow_fallbacks


@pytest.mark.asyncio
async def test_warm_fork_auth_failure_does_not_retry_cold_without_an_eligible_fallback() -> None:
    error = AuthenticationFailed("bad key", provider="openai")
    primary = summary_model("Unexpected cold retry", model_id=_ID.id, provider=_ID.provider)
    backup = summary_model("Blocked fallback")
    warm, summarizer, fork, runs = _fork_case([_raise_step(error)], primary, xml_fallback=backup)
    [route] = summarizer.fallbacks
    summarizer = replace(summarizer, fallbacks=(replace(route, eligible=lambda: False),))

    with pytest.raises(AuthenticationFailed) as raised:
        await summarize_runs(summarizer, None, runs, fork=fork)

    assert raised.value is error
    assert len(warm.requests) == 1
    assert not primary.requests
    assert not backup.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        AuthenticationFailed("bad key", provider="openai"),
        CodexIncludedUsageExhausted("Included usage exhausted", provider="codex"),
    ],
    ids=["auth", "codex-exhausted"],
)
@pytest.mark.parametrize("failure", ["dispatch", "load", "no-backup"])
async def test_warm_fork_skips_primary_xml_when_backup_cannot_serve(error: ProviderError, failure: str) -> None:
    quota = ProviderError("Backup quota exhausted", provider="openai", code=QUOTA_EXHAUSTED)
    primary = summary_model("Unexpected cold retry", model_id=_ID.id, provider=_ID.provider)
    backup = summary_model(quota, default=None)
    warm, summarizer, fork, runs = _fork_case(
        [_raise_step(error)],
        primary,
        xml_fallback=None if failure == "no-backup" else backup,
    )
    if failure == "load":

        def fail_to_load() -> Never:
            raise quota

        [route] = summarizer.fallbacks
        summarizer = replace(summarizer, fallbacks=(replace(route, model=None, loader=fail_to_load),))

    with pytest.raises(ProviderError) as raised:
        await summarize_runs(summarizer, None, runs, fork=fork)

    assert raised.value is (quota if failure == "dispatch" else error)
    assert len(warm.requests) == 1
    assert not primary.requests
    assert len(backup.requests) == int(failure == "dispatch")


@pytest.mark.asyncio
async def test_warm_fork_codex_exhaustion_skips_the_bound_active_provider() -> None:
    error = CodexIncludedUsageExhausted("Included usage exhausted", provider="codex")
    primary = summary_model("Unexpected cold retry", model_id=_ID.id, provider=_ID.provider)
    warm, summarizer, fork, runs = _fork_case([_raise_step(error)], primary)
    summarizer = replace(summarizer, fallbacks=(SummaryModel(warm, "active", 50_000),))

    with pytest.raises(CodexIncludedUsageExhausted) as raised:
        await summarize_runs(summarizer, None, runs, fork=fork)

    assert raised.value is error
    assert len(warm.requests) == 1
    assert not primary.requests


@pytest.mark.parametrize("backup_fails", [False, True], ids=["backup-serves", "primary-xml-last"])
@pytest.mark.asyncio
async def test_fork_timeout_downgrades_to_cold_xml(*, backup_fails: bool) -> None:
    primary = summary_model("primary XML", model_id=_ID.id, provider=_ID.provider)
    fallback = summary_model(
        ProviderError("no quota", provider="openai", code=QUOTA_EXHAUSTED) if backup_fails else "fallback XML",
        model_id="fallback-model",
    )
    fork_model, summarizer, fork, runs = _fork_case(
        [_wait_step(asyncio.Event())],
        primary,
        xml_fallback=fallback,
        timeout_s=0.01,
    )
    attempts: list[str] = []
    summarizer = replace(summarizer, on_model_attempt=attempts.append)

    summary, served = await summarize_runs(summarizer, None, runs, fork=fork)

    assert len(fork_model.requests) == len(fallback.requests) == 1
    assert is_transient_context(fork_model.requests[0].messages[-1].content)
    for request in [*fallback.requests, *primary.requests]:
        assert "<new_conversation>" in request.messages[-1].get_content_string()
    if backup_fails:
        assert (summary, served) == ("primary XML", summarizer.model.name)
        assert attempts == [summarizer.model.name, "fallback", summarizer.model.name]
        assert len(primary.requests) == 1
    else:
        assert (summary, served) == ("fallback XML", "fallback")
        assert attempts == [summarizer.model.name, "fallback"]
        assert not primary.requests


@pytest.mark.asyncio
async def test_fork_refusal_does_not_revisit_primary_after_cold_fallback_fails() -> None:
    primary = summary_model("unexpected primary XML", model_id=_ID.id, provider=_ID.provider)
    fallback = summary_model(ProviderError("no quota", provider="openai", code=QUOTA_EXHAUSTED))
    fork_model, summarizer, fork, runs = _fork_case(
        [_raise_step(ModelSafeguardRefusal(provider="openai"))],
        primary,
        xml_fallback=fallback,
    )

    with pytest.raises(ProviderError, match="no quota"):
        await summarize_runs(summarizer, None, runs, fork=fork)

    [warm_request] = fork_model.requests
    [cold_request] = fallback.requests
    assert is_transient_context(warm_request.messages[-1].content)
    assert "<new_conversation>" in cold_request.messages[-1].get_content_string()
    assert not primary.requests


@pytest.mark.parametrize("warm", [True, False], ids=["warm-refusal", "cold-refusal"])
@pytest.mark.asyncio
async def test_pre_dispatch_policy_block_on_xml_fallback_does_not_replace_the_primary_failure(*, warm: bool) -> None:
    refusal = ModelSafeguardRefusal(provider="openai")
    primary = summary_model("Cold primary summary" if warm else refusal, model_id=_ID.id, provider=_ID.provider)
    backup = summary_model("Unexpected backup summary")
    warm_model, summarizer, fork, runs = _fork_case([_raise_step(refusal)], primary, xml_fallback=backup)
    policy_error = AIPolicyError("chat", "models.fallback", ("cloud",), frozenset({"local"}), None)
    denied: list[ModelRequest] = []

    def deny_backup(_inner: ModelProvider, request: ModelRequest) -> Never:
        denied.append(request)
        raise policy_error

    [route] = summarizer.fallbacks
    guarded = replace(route, model=WrappedProvider(backup, deny_backup), eligible=lambda: True)
    summarizer = replace(summarizer, fallbacks=(guarded,))

    if warm:
        assert await summarize_runs(summarizer, None, runs, fork=fork) == ("Cold primary summary", "primary")
    else:
        with pytest.raises(ModelSafeguardRefusal) as raised:
            await summarize_runs(summarizer, None, runs)
        assert raised.value is refusal

    assert len(warm_model.requests) == int(warm)
    assert len(primary.requests) == len(denied) == 1
    assert not backup.requests


@pytest.mark.asyncio
async def test_fork_usage_save_failure_warns_and_fatal_errors_propagate() -> None:
    metrics = MessageMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=20, cache_read_tokens=800))
    xml_primary = summary_model("never", model_id=_ID.id, provider=_ID.provider)
    _, summarizer, fork, runs = _fork_case(
        summary_steps(summary_turn("fork-ok", usage=metrics)),
        xml_primary,
        on_usage=_broken_usage,
    )
    with capture_logs() as logs:
        summary, _ = await summarize_runs(summarizer, None, runs, fork=fork)
    assert (summary, xml_primary.requests) == ("fork-ok", [])
    assert any(entry.get("event") == "compaction_summary_usage_save_failed" for entry in logs)
    assert any(entry.get("compaction_strategy") == "fork" and entry.get("cache_read_tokens") == 800 for entry in logs)

    xml_primary = summary_model("never", model_id=_ID.id, provider=_ID.provider)
    _, summarizer, fork, runs = _fork_case(
        [_raise_step(AuthenticationFailed("bad key", provider="openai"))],
        xml_primary,
    )
    with pytest.raises(AuthenticationFailed):
        await summarize_runs(summarizer, None, runs, fork=fork)
    assert xml_primary.requests == []

    started = asyncio.Event()
    xml_primary = summary_model("never", model_id=_ID.id, provider=_ID.provider)
    _, summarizer, fork, runs = _fork_case([_wait_step(started)], xml_primary)
    task = asyncio.create_task(summarize_runs(summarizer, None, runs, fork=fork))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert xml_primary.requests == []


@pytest.mark.asyncio
async def test_fork_concurrent_conversation_change_aborts_before_persist(tmp_path: Path) -> None:
    _, _, storage = _fork_config(tmp_path)
    template, concurrent_fork = ModelRequest(messages=()), ScriptedModel([])
    seed_session(storage, _session("sess-race", runs=[_warm_run(concurrent_fork, template, 1_000)]))
    loaded = storage.load_session("sess-race")
    assert loaded is not None

    async def mutate_store() -> None:
        delete_runs(storage, ["r1"], session_id="sess-race")

    concurrent_fork.turns.append([Await(mutate_store), *summary_steps("stale fork summary")])
    xml_primary = summary_model("never", model_id=_ID.id, provider=_ID.provider)
    fork = build_scope_fork(
        sizer=RequestSizer(concurrent_fork, "openai"),
        template=template,
        system_messages=_SYS,
        context_window=100_000,
        reserve_tokens=4_096,
        scope=TEST_AGENT_SCOPE,
        summary=loaded.summary,
        runs=loaded.runs,
    )
    summarizer = _summarizer(xml_primary, sid="sess-race")

    async def complete_outcome(outcome: Any) -> Any:  # noqa: ANN401
        return outcome

    with pytest.raises(RuntimeError, match="changed during compaction"):
        await compact_scope_history(
            storage=storage,
            session=loaded,
            mode="auto",
            summarizer=summarizer,
            available_history_budget=50_000,
            max_summary_tokens=50_000,
            before_tokens=1_000,
            replay_window_tokens=100_000,
            threshold_tokens=80_000,
            progress=None,
            complete=complete_outcome,
            model=concurrent_fork,
            fork=fork,
        )
    assert (xml_primary.requests, summary_rows_of(storage, TEST_AGENT_SCOPE.key, "sess-race")) == ([], [])


@pytest.mark.asyncio
async def test_passing_warm_fork_summary_is_tokenized_only_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warm fork summary passing max_summary_tokens is validated once in summarizer, not re-tokenized by callers."""
    _, _, storage = _fork_config(tmp_path)
    template = ModelRequest(messages=())
    fork_model = ScriptedModel([summary_steps("Concise fork summary")], identity=_ID)
    seed_session(storage, _session("sess-once", runs=[_warm_run(fork_model, template, 1_000)]))
    loaded = storage.load_session("sess-once")
    assert loaded is not None
    xml_primary = summary_model("never", model_id=_ID.id, provider=_ID.provider)
    fork = build_scope_fork(
        sizer=RequestSizer(fork_model, "openai"),
        template=template,
        system_messages=_SYS,
        context_window=100_000,
        reserve_tokens=4_096,
        scope=TEST_AGENT_SCOPE,
        summary=loaded.summary,
        runs=loaded.runs,
    )
    checked: list[str] = []

    def counted_estimate(summary: str, model: ModelProvider, *, upper_bound: bool) -> int:
        assert upper_bound
        checked.append(summary)
        return estimate_summary_text_tokens(summary, model, upper_bound=upper_bound)

    monkeypatch.setattr("mindroom.history.summarizer.estimate_summary_text_tokens", counted_estimate)

    async def complete_outcome(outcome: Any) -> Any:  # noqa: ANN401
        return outcome

    outcome = await compact_scope_history(
        storage=storage,
        session=loaded,
        mode="auto",
        summarizer=_summarizer(xml_primary, sid="sess-once"),
        available_history_budget=50_000,
        max_summary_tokens=50_000,
        before_tokens=1_000,
        replay_window_tokens=100_000,
        threshold_tokens=80_000,
        progress=None,
        complete=complete_outcome,
        model=fork_model,
        fork=fork,
    )
    assert outcome is not None
    assert checked == ["Concise fork summary"]
    assert xml_primary.requests == []


def _small_probe() -> str:
    """Return a small result so only the scripted usage crosses the fold limit."""
    return "Sample verified."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("case", "warm"),
    [
        ("stored", True),
        ("current", True),
        ("local", True),
        ("manual", True),
        ("unknown-stored", False),
        ("unknown-current", False),
        ("wrong-current", False),
        ("wrong-request", False),
        ("pre-approval", False),
        ("unknown-local", False),
    ],
)
async def test_mid_turn_native_fork_requires_the_frozen_coverage_basis(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    *,
    warm: bool,
) -> None:
    env = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500, threshold_tokens=1_600)
    scoped, manual = case not in {"local", "unknown-local"}, case == "manual"
    native = NativeCompactionReplay(route="samples", threshold=1_600)
    checkpoint = [{"type": "compaction", "encrypted_content": "sample-checkpoint"}]
    sid = "mid-turn-native"
    prior = []
    if case in {"stored", "unknown-stored", "pre-approval"}:
        earlier = _completed_run("checkpointed")
        recorded = None if case == "unknown-stored" else replay_basis(None, ())
        record_native_checkpoint(earlier.messages[-1], checkpoint, replace(native, basis=recorded))
        if case == "pre-approval":
            # This run arrived during an approval pause and sorts before the resumed checkpoint owner.
            prior.append(_completed_run("while-paused"))
        prior.append(earlier)
        seed_session(env[2], _session(sid, runs=prior))
    basis = replay_basis(None, prior)
    initial = calls(tool_call("_small_probe", "first"), metrics=usage(180, 20))
    if case in {"current", "local", "unknown-current", "wrong-current", "unknown-local"}:
        recorded = basis if case in {"current", "local"} else "other-history" if case == "wrong-current" else None
        end = initial[-1]
        assert isinstance(end, TurnCompleted)
        record_native_checkpoint(end.message, checkpoint, replace(native, basis=recorded))
    fold_call = (
        tool_call("compact_context", "fold", focus="Keep samples") if manual else tool_call("_small_probe", "fold")
    )
    turns = [initial, calls(fold_call, metrics=usage(180 if manual else 2_200, 20))]
    summary = formatted_summary("Two samples checked.")
    if warm:
        turns.append(summary_steps(summary))
    turns.append(answer("Finished."))
    # The no-checkpoint client route used to allow a fork without checking the request's basis at all.
    model = ScriptedModel(
        turns,
        capabilities=Capabilities(native_compaction=True, native_compaction_client_triggered=True),
    )
    template = ModelRequest(
        messages=(),
        native_compaction=replace(native, basis="other-history" if case == "wrong-request" else basis),
        portable_replay=True,
    )
    xml_calls = SummaryCalls(summary=summary)
    with capture_logs() as logs:
        record = await _run_mid_turn(
            monkeypatch,
            env,
            model,
            sid,
            scoped=scoped,
            tools=[_small_probe],
            request_template=template,
            xml_calls=xml_calls,
            manual=manual,
        )
    assert record.content == "Finished."
    if warm:
        assert not xml_calls.inputs
        assert len(model.requests) == 4
        previous, fork, rewritten = model.requests[1:]
        assert fork.native_compaction == template.native_compaction
        assert fork.messages[: len(previous.messages)] == previous.messages
        assert is_transient_context(fork.messages[-1].content)
        if manual:
            assert "Keep samples" in str(fork.messages[-1].content)
    else:
        assert len(xml_calls.inputs) == 1
        assert len(model.requests) == 3
        assert any(entry.get("fork_skip_reason") == "native_basis_unproven" for entry in logs)
        rewritten = model.requests[-1]
    assert rewritten.native_compaction is None
    assert any(
        is_compaction_summary(message) and "Two samples checked." in str(message.content)
        for message in rewritten.messages
    )


@pytest.mark.asyncio
async def test_queued_compaction_after_native_mid_turn_fold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, paths, storage = _fork_config(tmp_path, reserve_tokens=500, replay_window_tokens=2_500)
    sid = "native-fold-then-queued"
    native = NativeCompactionReplay(route="samples", threshold=1_600, basis=replay_basis(None, ()))
    model = ScriptedModel(
        [
            calls(tool_call("compact_context", "fold"), metrics=usage(180, 20)),
            summary_steps(formatted_summary("Sample check in progress.")),
            answer("Sample verified.", metrics=usage(400, 10)),
            summary_steps(formatted_summary("Sample check complete.")),
        ],
        capabilities=Capabilities(native_compaction=True, native_compaction_trigger_optional=True),
    )
    record = await _run_mid_turn(
        monkeypatch,
        (config, paths, storage),
        model,
        sid,
        scoped=True,
        tools=[_small_probe],
        request_template=ModelRequest(messages=(), native_compaction=native, portable_replay=True),
        manual=True,
    )
    assert record.content == "Sample verified."
    first, mid_turn_fork, last = model.requests
    assert first.native_compaction == native
    assert is_transient_context(mid_turn_fork.messages[-1].content)
    assert last.native_compaction is None

    ctx = _scope_ctx(storage, sid, config, paths)
    assert ctx.session is not None
    set_force_compaction(storage, session=ctx.session, forced=True)
    incoming = ModelRequest(messages=(), tools=last.tools, portable_replay=True)
    prepared = await prepare_scope_history(
        sizer=RequestSizer(model, "openai"),
        frame=RequestFrame(incoming, _SYS, TurnMessages(prompt=_msg("user", "Next sample."))),
        resolved_inputs=_inputs(config),
        runtime_paths=paths,
        config=config,
        scope_context=ctx,
        compaction_lifecycle=RecordingCompactionLifecycle(),
        pipeline_timing=None,
        allow_native_compaction=True,
    )
    assert prepared.compaction_reply_outcome == "success"
    (fork,) = model.requests[3:]
    assert is_transient_context(fork.messages[-1].content)
    assert fork.native_compaction is None
    assert fork.tools == last.tools
    assert request_prefixes(model, fork)[len(last.messages)] == record.messages[-1].meta.request_identity


def _wire_native_model(
    route: str,
    tmp_path: Path,
    bodies: list[dict[str, Any]],
    *,
    input_tokens: int,
) -> ModelProvider:
    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        text = "Checked the samples." if len(bodies) == 1 else formatted_summary("Record the sample count")
        if route.startswith("claude"):
            return sse_reply(
                [{"type": "text", "text": text}],
                usage={"input_tokens": input_tokens - 1_000, "output_tokens": 20, "cache_read_input_tokens": 1_000},
            )
        return _responses_sse(len(bodies), text, input_tokens=input_tokens, cached_tokens=1_000)

    extra: dict[str, Any] = {"api_key": "test-key"}
    if route.startswith("claude"):
        extra["extended_cache_time"] = False
        if route != "claude-client":
            extra["base_url"] = "https://openrouter.ai/api"
        if route == "claude-authored":
            extra["context_management"] = {
                "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 60_000}}],
            }
        client = httpx2.AsyncClient(transport=httpx2_transport(respond))
        cfg = {"provider": "anthropic", "id": "claude-sonnet-5-6", "extra_kwargs": extra}
        with isolated_provider_environment():
            return pipeline_provider(provider_for(cfg, tmp_path, client))
    if route == "codex":
        extra = {"codex_home": "<codex_home>"}
    if route == "responses-authored":
        extra["request_params"] = {"context_management": [{"type": "compaction", "compact_threshold": 60_000}]}
    cfg = {"provider": "codex" if route == "codex" else "openai", "id": "gpt-5.4", "extra_kwargs": extra}
    return pipeline_provider(openai_family_adapter(cfg, tmp_path, respond))


@pytest.mark.asyncio
@pytest.mark.parametrize("mid_turn", [False, True], ids=["stored", "mid-turn"])
@pytest.mark.parametrize("checkpoint", [False, True], ids=["raw", "checkpoint"])
@pytest.mark.parametrize(
    ("route", "input_tokens", "skip"),
    [
        ("responses", 8_000, None),
        ("codex", 8_000, None),
        ("claude-auto", 8_000, None),
        ("claude-client", 8_000, None),
        ("responses", 61_000, None),
        ("claude-auto", 61_000, "near_native_trigger"),
        ("claude-authored", 8_000, "authored_native_trigger"),
    ],
)
async def test_native_text_fork_preserves_serialized_prefix(
    tmp_path: Path,
    route: str,
    input_tokens: int,
    skip: str | None,
    *,
    checkpoint: bool,
    mid_turn: bool,
) -> None:
    bodies: list[dict[str, Any]] = []
    model = _wire_native_model(route, tmp_path, bodies, input_tokens=input_tokens)
    config, paths, storage = _fork_config(tmp_path / "scope", reserve_tokens=1_000, threshold_tokens=60_000)
    native_route = model.native_history_route
    assert native_route is not None
    native = native_route.native_compaction_settings(threshold=60_000, history_generation="", allow_authored=True)
    assert native is not None
    prior_runs = []
    if checkpoint:
        earlier = _msg("assistant", "Earlier sample results")
        block = {"type": "compaction", "content": "Two samples checked", "signature": "signed-sample"}
        if not route.startswith("claude"):
            block = {"type": "compaction", "id": "cmp_sample", "encrypted_content": "opaque-sample"}
        record_native_checkpoint(earlier, [block], replace(native, basis=replay_basis(None, ())))
        prior_runs.append(_completed_run("earlier", messages=[_msg("user", "Check two samples."), earlier]))
    history = scope_history_messages(prior_runs, scope=TEST_AGENT_SCOPE)
    prompt = _msg("user", "Verify the results.")
    pending = replace(native, basis=replay_basis(None, prior_runs))
    live = ModelRequest(messages=(*_SYS, *history, prompt), native_compaction=pending, portable_replay=True)
    reply = (await complete(model, live)).message
    stamp_request_identity(reply, model, live)
    if mid_turn:
        fork = SummaryFork(
            RequestSizer(model, "anthropic" if route.startswith("claude") else "openai"),
            replace(live, messages=(*live.messages, reply)),
            100_000,
            1_000,
            mid_turn=True,
            native_basis=pending.basis,
        )
    else:
        runs = [*prior_runs, _completed_run("anchor", messages=[prompt, reply])]
        seed_session(storage, _session("native-wire", runs=runs))
        ctx = _scope_ctx(storage, "native-wire", config, paths)
        assert ctx.session is not None
        remember_fork_frame(warm_frame_key(storage.identity_key, TEST_AGENT_SCOPE, ctx.session_id), live)
        fork = await scope_fork_from_warm_frame(ctx, _inputs(config), model=model, config=config, runs=ctx.session.runs)
    assert fork is not None
    request, reason = prepare_fork_request(fork, summary_prompt="Summarize", summary_model_identity=model.identity)
    assert reason == skip
    if skip is not None:
        assert request is None
        assert len(bodies) == 1
        return

    assert request is not None
    assert request.native_compaction is not None
    assert (await complete(model, request)).content == formatted_summary("Record the sample count")
    previous, summary = bodies
    key = "messages" if route.startswith("claude") else "input"
    assert summary[key][: len(previous[key])] == previous[key]
    assert ("compaction" in json.dumps(previous[key])) is checkpoint
    if route == "claude-auto":
        assert summary["context_management"] == previous["context_management"]
        assert summary["context_management"]["edits"][0]["trigger"] == {"type": "input_tokens", "value": 60_000}
    else:
        assert "context_management" not in summary
        if route in {"responses", "codex"}:
            assert previous["context_management"] == [{"type": "compaction", "compact_threshold": 60_000}]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["claude-authored", "responses-authored"])
async def test_goal_fork_refuses_authored_compaction_without_typed_replay(tmp_path: Path, route: str) -> None:
    bodies: list[dict[str, Any]] = []
    model = _wire_native_model(route, tmp_path, bodies, input_tokens=8_000)
    native_route = model.native_history_route
    assert native_route is not None
    goal_text = "Keep checking samples until verified."
    goal = Message(role="user", content=goal_text, ephemeral=True)
    live = ModelRequest(
        messages=(*_SYS, _msg("user", "Verify the results."), goal),
        native_compaction=native_route.native_compaction_settings(
            threshold=60_000,
            history_generation="",
            allow_authored=True,
        ),
        portable_replay=True,
    )
    assert live.native_compaction is None
    reply = (await complete(model, live)).message
    stamp_request_identity(reply, model, live)
    (body,) = bodies
    if route == "claude-authored":
        assert body["context_management"] == {
            "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 60_000}}],
        }
    else:
        assert body["context_management"] == [{"type": "compaction", "compact_threshold": 60_000}]
    assert goal_text in json.dumps(body)

    fork = SummaryFork(
        RequestSizer(model, route),
        replace(live, messages=(*live.messages, reply)),
        100_000,
        1_000,
        mid_turn=True,
    )
    request, reason = prepare_fork_request(fork, summary_prompt="Summarize", summary_model_identity=model.identity)
    assert request is None
    assert reason == "authored_native_trigger"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        "required",
        "required-canonical",
        "required-new-system",
        "required-new-tools",
        "large-prompt",
        "queued",
        "queued-canonical",
        "queued-no-tools",
        "ephemeral",
        "ephemeral-canonical",
        "live",
        "restart",
        "idle",
    ],
)
async def test_stored_text_compaction_on_native_capable_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    bodies: list[dict[str, Any]] = []
    # Codex can run a text idle fork, but cannot attach an on-demand Responses checkpoint.
    model = _wire_native_model("codex" if entry == "idle" else "responses", tmp_path, bodies, input_tokens=22_000)
    config, paths, storage = _fork_config(
        tmp_path / "scope",
        reserve_tokens=1_000,
        threshold_tokens=12_000,
        replay_window_tokens=26_000,
    )
    inputs = _inputs(config)
    route = model.native_history_route
    assert route is not None
    native = route.native_compaction_settings(threshold=12_000, history_generation="", allow_authored=False)
    live = ModelRequest(
        messages=(*_SYS, _msg("user", "Results from the sample batch. " * 3_100)),
        tools=(_TOOL,),
        native_compaction=None if entry.endswith("-canonical") else native,
        portable_replay=True,
    )
    reply = (await complete(model, live)).message
    stamp_request_identity(reply, model, live)
    sid = "warm-native"
    seed_session(storage, _session(sid, runs=[_completed_run("r1", messages=[live.messages[-1], reply])]))
    ctx = _scope_ctx(storage, sid, config, paths)
    assert ctx.session is not None
    if entry.startswith("queued") or entry in {"live", "restart"}:
        set_force_compaction(storage, session=ctx.session, forced=True)
    if entry not in {"required", "restart"}:
        remember_fork_frame(warm_frame_key(storage.identity_key, TEST_AGENT_SCOPE, sid), live)
    install_model_providers(monkeypatch, {"default": model})
    if entry == "live":
        assert not await compact_scope_now(ctx, inputs, lambda: model, RecordingCompactionLifecycle(), config, paths)
    elif entry == "idle":
        assert await compact_idle_scope(ctx, inputs, model, config, idle_threshold=8_000) is not None
    else:
        repeats = {"required": 1_700, "large-prompt": 4_300}.get(entry, 3_000 if entry.startswith("required") else 1)
        turn = TurnMessages(
            prompt=_msg("user", "Next sample. " * repeats),
            transient=(Message(role="user", content="Incoming goal", ephemeral=True),)
            if entry.startswith("ephemeral")
            else (),
        )
        system = (_msg("system", "New instructions."),) if entry == "required-new-system" else _SYS
        tools = (*live.tools, replace(_TOOL, name="check_samples")) if entry == "required-new-tools" else live.tools
        restricted = entry == "queued-no-tools"
        template = ModelRequest(messages=(), tools=tools)
        with detached_requester_context(
            DetachedRequesterContext(
                "@reader:example.org",
                config,
                paths,
                isolated_membership_index(),
                lambda: config,
                None,
                turn_restrictions=TurnRestrictions(no_tools=True),
            )
            if restricted
            else None,
        ):
            prepared = await prepare_scope_history(
                sizer=RequestSizer(model, "openai"),
                frame=RequestFrame(template.without_tools() if restricted else template, system, turn),
                resolved_inputs=inputs,
                runtime_paths=paths,
                config=config,
                scope_context=ctx,
                compaction_lifecycle=RecordingCompactionLifecycle(),
                pipeline_timing=None,
                allow_native_compaction=True,
            )
        if entry.startswith("required") or entry == "large-prompt":
            assert prepared.compaction_decision.reason == "request_exceeds_limit"
            assert (prepared.static_tokens >= 12_000) is (entry == "large-prompt")
            assert prepared.static_tokens < 25_000  # Only the combined request exceeds the hard limit.
        assert prepared.compaction_reply_outcome == "success"
        assert prepared.native_history is not None
        assert prepared.native_history.native_compaction is None
    assert ctx.session.summary is not None
    previous, summary = bodies
    assert "context_management" not in summary
    if entry in {"restart", "queued-no-tools"}:
        assert summary["input"][-1]["content"].startswith("<new_conversation>")
        assert "Results from the sample batch." in summary["input"][-1]["content"]
        assert not summary.get("tools")
    else:
        assert summary["input"][: len(previous["input"])] == previous["input"]
        assert (summary["tools"], summary.get("instructions")) == (previous["tools"], previous.get("instructions"))
        assert all(text not in json.dumps(summary["input"]) for text in ("Next sample.", "Incoming goal"))


@pytest.mark.asyncio
@pytest.mark.parametrize("same_model", [True, False], ids=["same-model", "different-models"])
@pytest.mark.parametrize(
    "entry",
    ["required", "queued", "live", "restart", "auto-mid-turn", "compact-context", "idle"],
)
async def test_wire_compaction_follows_the_fallback_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    *,
    same_model: bool,
) -> None:
    await _wire_fallback_compaction(tmp_path, monkeypatch, entry, same_model=same_model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "entry",
    [
        "cooling",
        "removed",
        "denied",
        "explicit",
        "smaller-window",
        "failed",
        "reload-at-send",
        "allowance-unverified",
        "signed-out",
        "stage-fails",
    ],
)
async def test_wire_compaction_uses_primary_xml_when_fallback_fork_cannot_serve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    await _wire_fallback_compaction(tmp_path, monkeypatch, entry, same_model=True)


async def _wire_fallback_compaction(  # noqa: C901, PLR0912, PLR0915 - one table of routes and compaction entries
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    *,
    same_model: bool,
) -> None:
    mid_turn = entry in {"auto-mid-turn", "compact-context"}
    primary_cfg = ModelConfig(
        provider="codex",
        id="gpt-6.2-sol",
        context_window=48_000,
        tags=["primary"],
        fallbacks=["spare"],
        extra_kwargs={"auth_scope": "user", "connection": "primary"},
    )
    spare_cfg = ModelConfig(
        provider="codex",
        id=primary_cfg.id if same_model else "gpt-6.1-terra",
        context_window=9_000 if entry == "smaller-window" else 48_000,
        tags=["spare"],
        extra_kwargs={
            "auth_scope": "user",
            "connection": "spare",
            "require_included_usage": entry == "allowance-unverified",
        },
    )
    config, paths = _make_config(
        tmp_path,
        models={"default": primary_cfg, "spare": spare_cfg},
        defaults_compaction=CompactionConfig(
            enabled=True,
            reserve_tokens=500,
            replay_window_tokens=2_500 if mid_turn else 8_000,
            threshold_tokens=1_600 if mid_turn else 6_000,
        ),
    )
    config.prompts.pop("COMPACTION_SUMMARY_PROMPT")
    storage = create_session_storage("test_agent", config, paths, execution_identity=None)
    identity = ToolExecutionIdentity("matrix", "test_agent", "@alice:example.org", "!r:example.org", "$t", "$t", "wire")
    manager = get_runtime_credentials_manager(paths)

    def login(slot: str) -> None:
        write_codex_auth(
            user_codex_home(paths.storage_root, identity.requester_id, slot),
            {"auth_mode": "chatgpt", "tokens": {"access_token": unsigned_jwt({"exp": 4102444800}), "account_id": slot}},
            credentials_manager=manager,
        )

    login("primary")
    login("spare")
    requests: list[tuple[str, str, dict[str, Any]]] = []
    final_summary = formatted_summary("The samples were checked.")

    def respond(request: httpx2.Request) -> httpx.Response:
        slot = request.headers["chatgpt-account-id"]
        body = json.loads(request.content)
        prompt = json.dumps(body["input"])
        kind = "fork" if "CONTEXT COMPACTION" in prompt else "xml" if "<new_conversation>" in prompt else "reply"
        requests.append((slot, kind, body))
        if len(requests) == 1 or (entry == "failed" and (slot, kind) == ("primary", "xml")):
            return httpx2.Response(429, json={"error": {"code": "insufficient_quota", "message": "Quota exhausted"}})
        if entry == "failed" and kind == "fork":
            return httpx2.Response(400, json={"error": {"code": "context_length_exceeded", "message": "Too long"}})
        tool = (
            ("compact_context" if entry == "compact-context" else "probe_samples")
            if mid_turn and len(requests) == 2
            else None
        )
        text = "Samples checked." if kind == "reply" else final_summary
        return _responses_sse(len(requests), text, input_tokens=12_000, cached_tokens=1_000, tool=tool)

    if entry == "allowance-unverified":
        window = {"used_percent": 95, "limit_window_seconds": 18_000, "reset_after_seconds": 9_000}
        allowance = {
            "account_id": "spare",
            "plan_type": "pro",
            "rate_limit": {
                "allowed": True,
                "limit_reached": False,
                "primary_window": {**window, "reset_at": int(time.time()) + 9_000},
                "secondary_window": None,
            },
            "additional_rate_limits": None,
            "credits": None,
            "spend_control": None,
            "rate_limit_reached_type": None,
        }

        # The spare may answer the reply, then its allowance cannot be checked again for the summary.
        async def read_usage(*_args: object, **_kwargs: object) -> object:
            return "transient" if len(requests) > 1 else allowance

        monkeypatch.setattr(codex_usage, "_read_usage", read_usage)
    if entry == "stage-fails":

        def failing_inputs(*_args: object) -> Never:
            msg = "No inputs for this route"
            raise ModelStageError(msg)

        def bind_stage(name: str, *_args: object) -> object:
            projection = RequestProjection(lambda _inner, request: request, failing_inputs)
            return (lambda inner, request: inner.stream(request), projection) if name == "spare" else None

        monkeypatch.setattr(registry, "model_stage_binding", lambda *_args: (("test", "stage", None), bind_stage))
    if entry == "reload-at-send":

        def reconnect(home: str, **kwargs: Any) -> Any:  # noqa: ANN401
            if len(requests) == 2 and str(home).endswith("/spare"):
                live_config.models["default"].fallbacks = []
            return borrow_managed_codex_login(home, **kwargs)

        monkeypatch.setattr(openai_build, "borrow_managed_codex_login", reconnect)

    async with httpx2.AsyncClient(transport=httpx2_transport(respond)) as client:
        monkeypatch.setattr(
            registry,
            "build_openai_provider",
            lambda cfg, rt: build_provider(cfg, replace(rt, http_client=client)),
        )
        active = registry.build_model_provider(config, paths, "default", execution_identity=identity)
        route = active.native_history_route
        assert route is not None
        native = route.native_compaction_settings(threshold=1_600, history_generation="", allow_authored=False)
        template = ModelRequest(messages=(), native_compaction=native, portable_replay=True)
        with capture_logs() as logs:
            if mid_turn:

                def probe_samples() -> str:
                    """Produce enough actual replay to trigger compaction without primary usage evidence."""
                    return "sample verified " * 1_500

                record = await _run_mid_turn(
                    monkeypatch,
                    (config, paths, storage),
                    active,
                    "wire",
                    scoped=True,
                    request_template=template,
                    tools=[probe_samples],
                    manual=entry == "compact-context",
                    real_identity=identity,
                )
                assert record.content == "Samples checked."
            else:
                history = []
                if entry == "required":
                    tool_turn = calls(tool_call("search", "old_call"))[-1]
                    assert isinstance(tool_turn, TurnCompleted)
                    history = [
                        _completed_run(
                            "older",
                            messages=[
                                _msg("user", "Find earlier samples."),
                                tool_turn.message,
                                Message(role="tool", tool_call_id="old_call", content=TOOL_RESULT),
                                _msg("assistant", "Found the samples."),
                            ],
                        ),
                    ]
                question = _msg("user", "Check the samples. " * (1_650 if entry == "required" else 1))
                live = replace(
                    template,
                    messages=(*_SYS, *scope_history_messages(history, scope=TEST_AGENT_SCOPE), question),
                    tools=(_TOOL,),
                )
                reply = (await complete(active, live)).message
                seed_session(
                    storage,
                    _session("wire", runs=[*history, _completed_run("answered", messages=[question, reply])]),
                )
                ctx = replace(_scope_ctx(storage, "wire", config, paths), execution_identity=identity)
                assert ctx.session is not None
                if entry not in {"required", "restart"}:
                    remember_fork_frame(warm_frame_key(storage.identity_key, TEST_AGENT_SCOPE, "wire"), live)
                if entry == "signed-out":
                    (user_codex_home(paths.storage_root, identity.requester_id, "spare") / "auth.json").unlink()
                if entry == "cooling":
                    key = registry.model_cooldown_key(config, "spare", runtime_paths=paths, execution_identity=identity)
                    monkeypatch.setitem(fallback_stage._COOLDOWN_UNTIL, key, time.monotonic() + 60)
                live_config = config.model_copy(deep=True) if entry in {"removed", "reload-at-send"} else config
                if entry == "removed":
                    live_config.models["default"].fallbacks = []
                if entry == "denied":
                    live_config = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["primary"])})
                inputs = _inputs(config, compaction_model="default" if entry == "explicit" else None)
                if entry not in {"required", "idle"}:
                    set_force_compaction(storage, session=ctx.session, forced=True)
                with live_config_context(lambda: live_config):
                    if entry == "live":
                        assert not await compact_scope_now(
                            ctx,
                            inputs,
                            lambda: active,
                            RecordingCompactionLifecycle(),
                            config,
                            paths,
                        )
                    elif entry == "idle":
                        assert await compact_idle_scope(ctx, inputs, active, config, idle_threshold=1) is None
                    else:
                        prepared = await prepare_scope_history(
                            sizer=request_sizer(active, config, "default"),
                            frame=RequestFrame(
                                replace(template, tools=live.tools),
                                _SYS,
                                TurnMessages(prompt=_msg("user", "Continue.")),
                            ),
                            resolved_inputs=inputs,
                            runtime_paths=paths,
                            config=config,
                            scope_context=ctx,
                            compaction_lifecycle=RecordingCompactionLifecycle(),
                            pipeline_timing=None,
                            allow_native_compaction=True,
                        )
                        assert prepared.compaction_reply_outcome == "success"
                assert not read_scope_state(ctx.session).pruned_tool_output_map()
    order = [(slot, kind) for slot, kind, _ in requests]
    assert order[:2] == [("primary", "reply"), ("spare", "reply")]
    if entry == "idle":
        assert order[2:] == []
        return
    if entry == "failed":
        assert order[2:] == [("spare", "fork"), ("primary", "xml"), ("spare", "xml")]
    elif entry in {
        "cooling",
        "removed",
        "denied",
        "explicit",
        "smaller-window",
        "reload-at-send",
        "allowance-unverified",
        "signed-out",
        "stage-fails",
    }:
        assert order[2:] == [("primary", "xml")]
        if entry == "reload-at-send":
            assert any(log.get("fork_skip_reason") == "fallback_no_longer_eligible" for log in logs)
        if entry == "allowance-unverified":
            assert any("Could not verify Codex included usage" in str(log.get("error")) for log in logs)
        if entry == "stage-fails":
            assert any(log.get("error") == "No inputs for this route" for log in logs)
        return
    else:
        assert order[2:] == [("spare", "fork"), *(("primary", "reply"),) * mid_turn]
    before, fork = requests[1][2], requests[2][2]
    assert fork["input"][: len(before["input"])] == before["input"]
    assert (fork.get("tools"), fork.get("instructions"), fork["prompt_cache_key"], fork["model"]) == (
        before.get("tools"),
        before.get("instructions"),
        before["prompt_cache_key"],
        before["model"],
    )
    assert "context_management" not in fork
    assert any(
        log["event"]
        == ("Compaction fork failed; falling back to XML summary" if entry == "failed" else "Compaction fork completed")
        and log["model_name"] == "spare"
        for log in logs
    )
