"""Model fallback chains: which failures fail over, in what order, and what the answer records."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Literal, Never, cast

import httpx2
import openai
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom.agent_loop.helper import complete_prompt_with_failed_usage
from mindroom.agent_loop.model_loop import EMPTY_REQUEST
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.ai_policy import AIPolicyError
from mindroom.ai_run_metadata import build_ai_run_metadata_content
from mindroom.budgets.pricing import model_prices
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.budgets import BudgetsConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ReasoningConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.error_handling import describe_reply_error
from mindroom.history.request_size import RequestSizer
from mindroom.history.summary_call import generate_compaction_summary
from mindroom.llm import errors
from mindroom.llm.errors import (
    DLP_BLOCKED,
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    TOKENS_PER_MINUTE,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ModelStageError,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ToolFreeRequestUnsupported,
    fails_over,
)
from mindroom.llm.media import File, Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    DeferredTools,
    ModelIdentity,
    ModelRequest,
    ModelSelected,
    NativeCompactionReplay,
    ReasoningDelta,
    ReasoningReset,
    RequestOverrides,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    ToolSpec,
    TurnCompleted,
    UsageReported,
)
from mindroom.llm.request_identity import request_prefixes
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers import registry
from mindroom.providers.anthropic.prompt_cache import prepare_request_body
from mindroom.providers.credentials import model_with_dashboard_key
from mindroom.providers.errors import classify_provider_error
from mindroom.providers.gemini import wire as gemini_wire
from mindroom.providers.openai.chat_wire import ChatWire, chat_request_kwargs
from mindroom.providers.openai.errors import provider_error
from mindroom.providers.openai.response_replay import RESPONSE_OUTPUT_KEY
from mindroom.providers.openai.responses_wire import (
    ConversationDigest,
    ResponsesWire,
    responses_request_kwargs,
)
from mindroom.providers.openai.settings import ChatSettings, ResponsesSettings
from mindroom.providers.pipeline import fallback as fallback_stage
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.providers.pipeline.connectivity import connectivity_retry_stream
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import RequestProjection, WrappedProvider
from mindroom.providers.registry import _fallback_chain, build_model_provider, build_single_model_provider
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.tool_system.runtime_context import live_config_context
from mindroom.usage.settlement import price_run_usage
from tests.fakes.request_sizing import PlainRequestSizing
from tests.fakes.token_counter import fake_token_counter
from tests.providers.bare_adapter import drain, drain_into
from tests.providers.gemini_ollama_support import build_adapter as build_gemini_adapter
from tests.providers.golden_support import pipeline_provider
from tests.providers.openai_family_support import openai_family_adapter

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelProvider, StreamEvent, TokenCounter
    from mindroom.llm.usage import HelperUsage

type _Step = StreamEvent | BaseException | Callable[[], None]


@pytest.fixture(autouse=True)
def _no_cooldowns() -> Iterator[None]:
    fallback_stage._COOLDOWN_UNTIL.clear()
    yield
    fallback_stage._COOLDOWN_UNTIL.clear()


@dataclass
class _Model(PlainRequestSizing):
    """Answer each request with the next scripted attempt, its last attempt repeating.

    An exception step raises, and a callable step runs while the attempt streams.
    """

    name: str
    attempts: list[list[_Step]]
    identity: ModelIdentity = field(init=False)
    capabilities: Capabilities = field(default_factory=Capabilities)
    native_history_route: None = None
    token_counter: TokenCounter = field(default_factory=fake_token_counter)
    model_params: dict[str, object] = field(default_factory=dict)
    requests: list[ModelRequest] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.identity = ModelIdentity(id=f"{self.name}-id", provider=f"{self.name}-provider")

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        for step in self.attempts[min(len(self.requests), len(self.attempts)) - 1]:
            if isinstance(step, BaseException):
                raise step
            if callable(step):
                step()
                continue
            yield step


def _answer(model: str, text: str = "answer") -> list[_Step]:
    message = Message(
        role="assistant",
        content=text,
        meta=MessageMeta(model=ModelProvenance(f"{model}-id", f"{model}-provider")),
    )
    return [TextDelta(text), TurnCompleted(message=message, stop_reason="end")]


def _quota(*, reset_in: float | None = None) -> ProviderError:
    return ProviderError(
        "The usage limit has been reached",
        provider="Codex",
        status_code=429,
        code=QUOTA_EXHAUSTED,
        retry_after_seconds=reset_in,
    )


def _chain(*models: _Model, context_window: int | None = None) -> list[ChainModel]:
    return [ChainModel(model.name, context_window, partial(lambda found: found, model), model.name) for model in models]


def _with_fallbacks(primary: _Model, *fallbacks: _Model, context_window: int | None = None) -> WrappedProvider:
    return WrappedProvider(
        primary,
        partial(
            fallback_stream,
            model_name=primary.name,
            chain=_chain(*fallbacks, context_window=context_window),
            cooldown_key=primary.name,
        ),
    )


def _find_fallback_stage(provider: ModelProvider) -> partial[AsyncIterator[StreamEvent]] | None:
    """Find the chain's stage without depending on unrelated wrappers."""
    while isinstance(provider, WrappedProvider):
        if isinstance(provider.stage, partial) and provider.stage.func is fallback_stream:
            return provider.stage
        provider = provider.inner
    return None


def _request(**fields: object) -> ModelRequest:
    return ModelRequest(messages=(Message(role="user", content="hello"),), **fields)


def _text(events: list[StreamEvent]) -> str:
    return "".join(event.text for event in events if isinstance(event, TextDelta))


async def _persisted_run(
    model: ModelProvider,
    *,
    run_id: str = "run",
    session_id: str = "session",
    raises: type[BaseException] | None = None,
    events: list[RunEvent] | None = None,
) -> RunRecord:
    saved: list[RunRecord] = []

    async def persist(record: RunRecord) -> None:
        saved.append(record)

    spec = AgentSpec(id="code", name="Code", model=model, system_messages=(), toolkits=())
    stream = run_agent(
        spec,
        [Message(role="user", content="hello")],
        ctx=RunContext(run_id=run_id, session=UnstoredSession(session_id)),
        persist=persist,
        request_template=EMPTY_REQUEST,
    )
    with pytest.raises(raises) if raises is not None else nullcontext():
        async for event in stream:
            if events is not None:
                events.append(event)
    [record] = saved
    return record


@pytest.mark.asyncio
async def test_a_quota_failure_fails_over_to_the_chain_in_order_and_logs_it() -> None:
    primary = _Model("merlin", [[_quota()]])
    codex = _Model("codex", [[ProviderUnavailable("down", provider="Codex", status_code=503)]])
    bedrock = _Model("bedrock", [_answer("bedrock")])

    with capture_logs() as logs:
        events = await drain(_with_fallbacks(primary, codex, bedrock), _request())

    assert _text(events) == "answer"
    assert [len(model.requests) for model in (primary, codex, bedrock)] == [1, 1, 1]
    used = [
        (log["from_model"], log["to_model"], log["error_type"]) for log in logs if log["event"] == "model_fallback_used"
    ]
    assert used == [("merlin", "codex", "ProviderError"), ("codex", "bedrock", "ProviderUnavailable")]
    assert all(log["log_level"] == "warning" for log in logs if log["event"] == "model_fallback_used")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "logged_code"),
    [("content_filter", "content_filter"), ("https://tester:fake-password@example.test", "https://***@example.test")],
    ids=["safeguard-code", "redacted-diagnostic"],
)
async def test_fallback_logs_only_the_redacted_provider_code(code: str, logged_code: str) -> None:
    primary = _Model("primary", [[ModelSafeguardRefusal(provider="Anthropic", provider_code=code)]])
    backup = _Model("backup", [_answer("backup")])

    with capture_logs() as logs:
        await drain(_with_fallbacks(primary, backup), _request())

    [fallback_log] = [log for log in logs if log["event"] == "model_fallback_used"]
    assert fallback_log["provider_code"] == logged_code


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["model-loop", "helper"])
async def test_pre_output_policy_denial_does_not_take_over_from_a_billed_refusal(
    caller: str,
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    billed = MessageMetrics(tokens=TokenCounts(input_tokens=12, output_tokens=3).with_totals())
    refusal = ModelSafeguardRefusal(provider="Anthropic", usage=billed)
    alpha = _Model("alpha", [[ReasoningDelta("Abandoned thought."), refusal]])
    alpha.identity = ModelIdentity(id="alpha-id", provider=refusal.provider)
    beta = _Model("beta", [_answer("beta")])
    config = Config(
        models={
            "alpha": ModelConfig(provider="anthropic", id=alpha.identity.id, tags=["local"], fallbacks=["beta"]),
            "beta": ModelConfig(provider="openai", id=beta.identity.id, tags=["cloud"]),
        },
    )
    restricted = config.model_copy(update={"ai_policy": AIPolicyConfig(default=["local"])})
    live = config

    def build_adapter(model: ModelConfig, *_args: object, **_kwargs: object) -> ModelProvider:
        nonlocal live
        if model.id == beta.identity.id:
            # Reload after beta passed the chain's eligibility check, but before its stream guard checks again.
            live = restricted
            return beta
        assert model.id == alpha.identity.id
        return alpha

    monkeypatch.setattr(registry, "_build_adapter", build_adapter)
    provider = build_model_provider(config, runtime_paths, "alpha")

    with live_config_context(lambda: live):
        if caller == "model-loop":
            events: list[RunEvent] = []
            record = await _persisted_run(provider, raises=ModelSafeguardRefusal, events=events)
            assert not any(isinstance(event, ReasoningReset) for event in events)
            metadata = build_ai_run_metadata_content(
                config,
                record,
                model_name="alpha",
                session_id="session",
                status=RunStatus.error,
            )[AI_RUN_METADATA_KEY]
            model = metadata["model"]
            assert (model["config"], model["provider"], model["id"]) == ("alpha", "Anthropic", "alpha-id")
            assert metadata["usage"]["total_tokens"] == billed.tokens.total_tokens
            metrics = record.metrics
            assert metrics is not None
        else:
            failed: list[HelperUsage] = []
            with pytest.raises(ModelSafeguardRefusal) as raised:
                await complete_prompt_with_failed_usage(provider, "Draft", on_failed_usage=failed.append)
            assert raised.value is refusal
            [reported] = failed
            assert (reported.provider, reported.model) == ("Anthropic", "alpha-id")
            metrics = reported.metrics

    assert live is restricted
    assert not beta.requests
    assert metrics.tokens == billed.tokens
    [detail] = (metrics.details or {})["model"]
    assert (detail.provider, detail.id, detail.tokens) == ("Anthropic", "alpha-id", billed.tokens)


@pytest.mark.parametrize(
    ("failure", "requests", "summary"),
    [
        pytest.param(
            RateLimited("still limited", provider="OpenAI", status_code=429),
            5,
            "backup-id hit OpenAI's rate limit. Try again shortly.",
            id="rate-limit",
        ),
        pytest.param(
            ContextWindowExceeded("too big", provider="OpenAI", status_code=400),
            1,
            "This conversation exceeded backup-id's context window. Compact the thread or start a new one.",
            id="context-window",
        ),
    ],
)
@pytest.mark.asyncio
async def test_terminal_fallback_error_names_the_fallback_and_keeps_primary_refusal_usage(
    monkeypatch: pytest.MonkeyPatch,
    failure: ProviderError,
    requests: int,
    summary: str,
) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    billed = MessageMetrics(tokens=TokenCounts(input_tokens=12, output_tokens=3).with_totals())
    primary = _Model("primary", [[ModelSafeguardRefusal(provider="Anthropic", usage=billed)]])
    primary.identity = ModelIdentity(id="primary-id", provider="Anthropic")
    backup = _Model("backup", [[failure]])
    backup.identity = ModelIdentity(id="backup-id", provider="OpenAI")
    chain = (ChainModel("backup", None, lambda: pipeline_provider(backup), "backup"),)
    provider = WrappedProvider(primary, partial(fallback_stream, model_name="primary", chain=chain, cooldown_key="p"))

    record = await _persisted_run(provider, raises=type(failure))

    assert (len(primary.requests), len(backup.requests)) == (1, requests)
    assert (record.model, record.model_provider, record.model_name) == ("backup-id", "OpenAI", "backup")
    info = describe_reply_error(failure, model_label=record.model, provider=record.model_provider)
    assert info.summary == summary
    assert record.metrics is not None
    assert record.metrics.tokens == billed.tokens
    [detail] = (record.metrics.details or {})["model"]
    assert (detail.provider, detail.id, detail.tokens) == ("Anthropic", "primary-id", billed.tokens)


@pytest.mark.asyncio
async def test_cooling_codex_routes_do_not_take_over_from_a_billed_refusal() -> None:
    billed = MessageMetrics(tokens=TokenCounts(input_tokens=12, output_tokens=3).with_totals())
    router = _Model("router", [[ModelSafeguardRefusal(provider="OpenRouter", usage=billed)]])
    router.identity = ModelIdentity(id="router-id", provider="OpenRouter")
    codex = [
        _Model(name, [[CodexIncludedUsageExhausted("Included usage exhausted; request not sent", provider="Codex")]])
        for name in ("codex-a", "codex-b", "codex-c")
    ]
    until = time.monotonic() + 60
    fallback_stage._COOLDOWN_UNTIL.update({route.name: until for route in codex})

    record = await _persisted_run(_with_fallbacks(codex[0], *codex[1:], router), raises=ModelSafeguardRefusal)

    assert (record.model, record.model_provider, record.model_name) == ("router-id", "OpenRouter", "router")
    assert record.metrics is not None
    assert record.metrics.tokens == billed.tokens
    [detail] = (record.metrics.details or {})["model"]
    assert (detail.provider, detail.id, detail.tokens) == ("OpenRouter", "router-id", billed.tokens)
    assert fallback_stage._COOLDOWN_UNTIL.keys() == {route.name for route in codex}
    assert all(reset > until for reset in fallback_stage._COOLDOWN_UNTIL.values())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcome",
    [None, ProviderUnavailable("upstream unavailable", provider="P"), _quota(), "refusal"],
    ids=["success", "unavailable", "sent-quota", "terminal-refusal"],
)
async def test_codex_exhaustion_after_a_refusal_resets_reasoning_once(
    outcome: ProviderError | Literal["refusal"] | None,
) -> None:
    thought = ReasoningDelta("Abandoned thought.")
    refusal = ModelSafeguardRefusal(provider="primary-provider")
    primary = _Model("primary", [[thought, refusal]])
    exhausted = CodexIncludedUsageExhausted("Included usage exhausted; request not sent", provider="Codex")
    fallbacks = [_Model("codex", [[exhausted]])]
    transitions = [ModelSelected(primary.identity, primary.name, primary.capabilities), thought, ReasoningReset()]
    if outcome == "refusal":
        outcome = refusal
    else:
        last = _Model("last", [[outcome] if outcome is not None else _answer("last")])
        fallbacks.append(last)
        transitions.append(ModelSelected(last.identity, last.name, last.capabilities))
    events: list[StreamEvent] = []

    with pytest.raises(type(outcome)) if outcome is not None else nullcontext() as raised:
        await drain_into(events, _with_fallbacks(primary, *fallbacks), _request())

    if raised is not None:
        assert raised.value is outcome
    assert [
        event for event in events if isinstance(event, ModelSelected | ReasoningDelta | ReasoningReset)
    ] == transitions
    assert _text(events) == ("answer" if outcome is None else "")


@pytest.mark.parametrize(
    "error",
    [
        InvalidRequest("bad body", provider="P", status_code=400),
        ProviderError("enterprise block", provider="P", status_code=403, code=DLP_BLOCKED),
        ContextWindowExceeded("too long", provider="P", status_code=400),
        ProviderError("forbidden", provider="P", status_code=403),
    ],
    ids=["invalid-request", "dlp", "context-window", "unknown"],
)
@pytest.mark.asyncio
async def test_a_failure_any_model_would_repeat_never_fails_over(error: ProviderError) -> None:
    fallback = _Model("fallback", [_answer("fallback")])

    with pytest.raises(type(error)):
        await drain(_with_fallbacks(_Model("primary", [[error]]), fallback), _request())

    assert fallback.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("committed", [TextDelta("visible"), StreamProgress(commits=True)])
async def test_refusal_never_switches_after_committed_output(committed: StreamEvent) -> None:
    primary = _Model("primary", [[committed, ModelSafeguardRefusal(provider="P")]])
    fallback = _Model("fallback", [_answer("fallback")])
    refused: set[str] = set()
    with pytest.raises(ModelSafeguardRefusal):
        await drain(_with_fallbacks(primary, fallback), _request(refused_routes=refused))
    assert not fallback.requests
    assert not refused


@pytest.mark.asyncio
@pytest.mark.parametrize("typed", [True, False], ids=["typed", "marker"])
async def test_refusal_never_sets_cooldown_or_invokes_sticky_recovery(*, typed: bool) -> None:
    error = (
        ModelSafeguardRefusal(provider="P") if typed else ProviderError("refused", provider="P", code=SAFEGUARD_REFUSAL)
    )
    error.retry_after_seconds = 3_600

    def recovery(*_args: object) -> Never:
        pytest.fail("A safeguard refusal is not a sticky replay rejection")

    primary = _Model(
        "primary",
        [[error], _answer("primary", "Primary recovered")],
        capabilities=Capabilities(sticky_replay_recovery=recovery),
    )
    fallback = _Model("fallback", [_answer("fallback")])
    chain = partial(fallback_stream, model_name=primary.name, chain=_chain(fallback), cooldown_key=primary.name)
    provider = WrappedProvider(pipeline_provider(primary), chain)
    assert _text(await drain(provider, _request())) == "answer"
    assert not fallback_stage._COOLDOWN_UNTIL
    assert _text(await drain(provider, _request())) == "Primary recovered"
    assert (len(primary.requests), len(fallback.requests)) == (2, 1)


@pytest.mark.asyncio
async def test_refused_routes_go_last_in_configured_order_until_they_recover() -> None:
    refusal = ModelSafeguardRefusal(provider="P")
    refusal.retry_after_seconds = 3_600
    primary = _Model("primary", [[refusal], [refusal], _answer("primary", "independent")])
    first = _Model("fb1", [[ModelSafeguardRefusal(provider="F1")], _answer("fb1", "recovered")])
    second = _Model("fb2", [_answer("fb2", "initial answer"), [_quota()]])
    provider = _with_fallbacks(primary, first, second)
    refused: set[str] = set()

    assert _text(await drain(provider, _request(refused_routes=refused))) == "initial answer"
    assert refused == {"primary", "fb1"}
    assert not fallback_stage._COOLDOWN_UNTIL

    events = await drain(provider, _request(refused_routes=refused))
    assert [event.model_name for event in events if isinstance(event, ModelSelected)] == ["fb2", "primary", "fb1"]
    assert refused == {"primary"}
    assert _text(await drain(provider, _request(refused_routes=refused))) == "recovered"
    assert _text(await drain(provider, _request())) == "independent"
    assert refused == {"primary"}
    assert not fallback_stage._COOLDOWN_UNTIL
    assert all(req.refused_routes is None for model in (primary, first, second) for req in model.requests)


@pytest.mark.asyncio
async def test_sticky_refusal_order_respects_global_cooldowns() -> None:
    models = [_Model(name, [[_quota()]]) for name in ("primary", "fb1", "fb2", "fb3")]
    until = time.monotonic() + 3_600
    cooldowns = {"primary": until, "fb1": until}
    fallback_stage._COOLDOWN_UNTIL.update(cooldowns)
    request = _request(refused_routes={"primary", "fb2"})
    events: list[StreamEvent] = []

    with pytest.raises(ProviderError, match="usage limit"):
        await drain_into(events, _with_fallbacks(models[0], *models[1:]), request)

    assert [event.model_name for event in events if isinstance(event, ModelSelected)] == [
        "fb3",
        "fb2",
        "fb1",
        "primary",
    ]
    assert cooldowns == fallback_stage._COOLDOWN_UNTIL


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", ["context_window", "ineligible", "pre_output_policy"])
async def test_a_demoted_primary_still_answers_if_the_fallback_is_skipped(skip: str) -> None:
    primary = _Model("primary", [_answer("primary", "last resort")])
    denial = AIPolicyError("chat", "backup", ("cloud",), frozenset({"local"}), None)
    backup = _Model("backup", [[denial]] if skip == "pre_output_policy" else [_answer("backup")])
    chain = _chain(backup, context_window=1 if skip == "context_window" else None)
    provider = WrappedProvider(
        primary,
        partial(
            fallback_stream,
            model_name="primary",
            chain=chain,
            cooldown_key="primary",
            allow_fallback=lambda _: skip != "ineligible",
        ),
    )
    refused = {"primary"}
    request = ModelRequest(messages=(Message(role="user", content="long " * 100),), refused_routes=refused)
    events = await drain(provider, request)

    assert [event.model_name for event in events if isinstance(event, ModelSelected)] == ["primary"]
    assert _text(events) == "last resort"
    assert len(backup.requests) == int(skip == "pre_output_policy")
    assert not refused


@pytest.mark.asyncio
@pytest.mark.parametrize("pin", ["warm_cache_only", "compact_on_demand"])
async def test_pinned_requests_do_not_use_or_clear_sticky_refusal(pin: str) -> None:
    primary = _Model("primary", [_answer("primary", "pinned")])
    backup = _Model("backup", [_answer("backup")])
    refused = {"primary"}
    request = _request(
        refused_routes=refused,
        overrides=RequestOverrides(warm_cache_only=pin == "warm_cache_only"),
        compact_on_demand=pin == "compact_on_demand",
    )
    assert _text(await drain(_with_fallbacks(primary, backup), request)) == "pinned"
    assert not backup.requests
    assert refused == {"primary"}
    assert primary.requests[0].refused_routes is None


@pytest.mark.asyncio
async def test_allow_fallbacks_false_bypasses_cooldown_and_selection() -> None:
    fallback_stage._COOLDOWN_UNTIL["primary"] = time.monotonic() + 3_600
    primary = _Model("primary", [_answer("primary", "Pinned route")])
    fallback = _Model("fallback", [_answer("fallback")])
    refused = {"primary"}
    request = _request(overrides=RequestOverrides(allow_fallbacks=False), refused_routes=refused)
    assert await drain(_with_fallbacks(primary, fallback), request) == primary.attempts[0]
    assert primary.requests == [request]
    assert primary.requests[0].refused_routes is None
    assert refused == {"primary"}
    assert not fallback.requests


@pytest.mark.asyncio
async def test_allow_fallbacks_false_keeps_replay_portable_after_a_fallback_answer() -> None:
    primary = _Model("primary", [_answer("primary")])
    fallback = _Model("fallback", [_answer("fallback")])
    request = ModelRequest(
        messages=(
            Message(role="assistant", content="Earlier answer", meta=MessageMeta(fallback_model="fallback")),
            Message(role="user", content="Follow-up"),
        ),
        overrides=RequestOverrides(allow_fallbacks=False),
    )

    await drain(_with_fallbacks(primary, fallback), request)

    assert primary.requests == [replace(request, portable_replay=True)]


@pytest.mark.parametrize(
    "error",
    [
        RateLimited("slow down", provider="P", status_code=429),
        ProviderUnavailable("overloaded", provider="P", status_code=529),
        AuthenticationFailed("not signed in", provider="P", status_code=401),
        ContextWindowExceeded("Request too large", provider="P", status_code=429, code=TOKENS_PER_MINUTE),
        ProviderError("Overloaded (Claude Code already retried the request.)", provider="P", status_code=529),
        ProviderError("conflict", provider="P", status_code=409),
        ProviderError(
            "currently overloaded (Claude Code already retried the request.)",
            provider="P",
            already_retried=True,
        ),
    ],
    ids=[
        "rate-limit",
        "unavailable",
        "auth",
        "tokens-per-minute",
        "route-retried",
        "conflict-409",
        "already-retried-statusless",
    ],
)
def test_a_failure_of_the_provider_alone_fails_over(error: ProviderError) -> None:
    assert fails_over(error)


@pytest.mark.asyncio
async def test_a_cancelled_request_never_fails_over() -> None:
    fallback = _Model("fallback", [_answer("fallback")])

    with pytest.raises(asyncio.CancelledError):
        await drain(_with_fallbacks(_Model("primary", [[asyncio.CancelledError()]]), fallback), _request())

    assert fallback.requests == []


@pytest.mark.parametrize(
    "output",
    [
        TextDelta("partial"),
        ToolCallReady({"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}),
    ],
    ids=["text", "tool-call"],
)
@pytest.mark.asyncio
async def test_no_failover_after_the_caller_received_output(output: StreamEvent) -> None:
    fallback = _Model("fallback", [_answer("fallback")])
    events: list[StreamEvent] = []

    with pytest.raises(ProviderUnavailable):
        await drain_into(events, _with_fallbacks(_Model("primary", [[output, _transient()]]), fallback), _request())

    assert [event for event in events if not isinstance(event, ModelSelected)] == [output]
    assert fallback.requests == []


def _transient() -> ProviderUnavailable:
    return ProviderUnavailable("connection reset", provider="P")


@pytest.mark.asyncio
@pytest.mark.parametrize("required_input", [False, True])
async def test_an_exhausted_chain_surfaces_the_last_failure(*, required_input: bool) -> None:
    last = _transient() if required_input else RateLimited("still limited", provider="Bedrock", status_code=429)
    provider = _with_fallbacks(
        _Model("primary", [[_quota()]]),
        _Model("codex", [[_transient()]]),
        _Model("b", [[last]]),
    )

    request = _request()
    if required_input:
        mail = Message(role="user", content="Another detail")
        request = replace(
            request,
            messages=(*request.messages, mail),
            optional_tail_id=mail.id,
            requires_optional_tail=True,
        )
    with pytest.raises(type(last)) as raised:
        await drain(provider, request)

    assert raised.value is last


@pytest.mark.asyncio
@pytest.mark.parametrize(("ephemeral", "required"), [(True, False), (False, False), (True, True)])
async def test_lazy_strict_fallback_omits_only_disposable_optional_tail(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ephemeral: bool,
    required: bool,
) -> None:
    primary = _Model("primary", [[_quota()]])
    fallback = _Model("fallback", [_answer("fallback")], capabilities=Capabilities(strict_tool_continuation=True))
    sized: list[ModelRequest] = []

    def size(request: ModelRequest) -> int:
        sized.append(request)
        return 10

    monkeypatch.setattr(fallback, "request_tokens", size)
    provider = _with_fallbacks(primary, fallback, context_window=1000)
    base = _request()
    tail = Message(role="user", content="Optional data", ephemeral=ephemeral)
    request = replace(base, messages=(*base.messages, tail), optional_tail_id=tail.id, requires_optional_tail=required)
    events = await drain(provider, request)

    omitted = ephemeral and not required
    assert primary.requests[0].messages == request.messages
    [sent] = fallback.requests
    assert sized == [sent]
    assert sent.messages == (base.messages if omitted else request.messages)
    turn = events[-1]
    assert isinstance(turn, TurnCompleted)
    assert turn.omitted_optional_tail is omitted


@pytest.mark.asyncio
async def test_a_fallback_is_sent_the_request_without_the_first_routes_replay_state() -> None:
    fallback = _Model("fallback", [_answer("fallback")])
    native = NativeCompactionReplay(route="primary-route", threshold=1000)

    events = await drain(_with_fallbacks(_Model("primary", [[_quota()]]), fallback), _request(native_compaction=native))

    [sent] = fallback.requests
    assert sent.native_compaction is None
    assert (sent.portable_replay, sent.strip_encrypted_replay, sent.prompt_hold) == (True, True, None)
    turn = events[-1]
    assert isinstance(turn, TurnCompleted)
    assert not turn.message.meta.attempt_rewritten
    assert turn.message.meta.request_identity == request_prefixes(fallback, sent)[-1]


@pytest.mark.asyncio
async def test_failed_primary_and_answering_fallback_keep_separate_usage_and_cost() -> None:
    config = Config(
        models={
            "paid": ModelConfig(
                provider="anthropic",
                id="claude-opus-5-6",
                pricing=ModelPricing(input=5, output=25),
                fallbacks=["cheap"],
            ),
            "cheap": ModelConfig(
                provider="openai",
                id="gpt-6-mini",
                pricing=ModelPricing(input=1, output=2),
            ),
        },
    )
    primary_usage = MessageMetrics(tokens=TokenCounts(input_tokens=1_000_000, total_tokens=1_000_000))
    fallback_usage = MessageMetrics(tokens=TokenCounts(input_tokens=500_000, total_tokens=500_000))
    primary = _Model(
        "paid",
        [
            [
                ReasoningDelta("Discard this thought"),
                UsageReported(primary_usage, final=False),
                ModelSafeguardRefusal(provider="Anthropic"),
            ],
        ],
    )
    primary.identity = ModelIdentity(id="claude-opus-5-6", provider="Anthropic")
    answer = Message(
        role="assistant",
        content="hi",
        meta=MessageMeta(model=ModelProvenance("gpt-6-mini", "OpenAI")),
        metrics=fallback_usage,
    )
    fallback = _Model(
        "cheap",
        [
            [
                UsageReported(fallback_usage, final=True),
                TextDelta("hi"),
                TurnCompleted(message=answer, stop_reason="end"),
            ],
        ],
    )
    fallback.identity = ModelIdentity(id="gpt-6-mini", provider="OpenAI")

    events: list[RunEvent] = []
    record = await _persisted_run(_with_fallbacks(primary, fallback), events=events)
    assert [event for event in events if isinstance(event, ReasoningDelta | ReasoningReset | TextDelta)] == [
        ReasoningDelta("Discard this thought"),
        ReasoningReset(),
        TextDelta("hi"),
    ]
    assert (record.model_provider, record.model, record.model_name) == ("OpenAI", "gpt-6-mini", "cheap")
    assert record.metrics is not None
    assert record.metrics.tokens.input_tokens == 1_500_000
    assert [
        (entry.provider, entry.id, entry.tokens.input_tokens) for entry in (record.metrics.details or {})["model"]
    ] == [
        ("Anthropic", "claude-opus-5-6", 1_000_000),
        ("OpenAI", "gpt-6-mini", 500_000),
    ]
    # Primary billed $5 (1M * $5/M) + fallback billed $0.50 (500k * $1/M) = $5.50.
    cost, _, _ = price_run_usage(
        record.metrics,
        record.provider_calls,
        model_provider=record.model_provider,
        model_id=record.model,
        prices=model_prices(config),
    )
    assert cost == pytest.approx(5.5)


@pytest.mark.asyncio
async def test_a_model_is_tried_last_until_the_reset_its_failure_named() -> None:
    primary = _Model("codex", [[_quota(reset_in=3600)], _answer("codex")])
    fallback = _Model("bedrock", [_answer("bedrock")])
    provider = _with_fallbacks(primary, fallback)

    await drain(provider, _request())
    with capture_logs() as logs:
        await drain(provider, _request())

    assert (len(primary.requests), len(fallback.requests)) == (1, 2)
    assert not [log for log in logs if log["event"] == "model_fallback_used"]
    fallback_stage._COOLDOWN_UNTIL["codex"] = time.monotonic() - 1
    events = await drain(provider, _request())
    assert len(primary.requests) == 2
    turn = events[-1]
    assert isinstance(turn, TurnCompleted)
    assert turn.message.meta.attempt_rewritten is False
    assert "codex" not in fallback_stage._COOLDOWN_UNTIL


@pytest.mark.asyncio
async def test_a_failure_without_a_reset_is_probed_again_on_the_next_request() -> None:
    primary = _Model("codex", [[_quota()]])
    provider = _with_fallbacks(primary, _Model("bedrock", [_answer("bedrock")]))

    await drain(provider, _request())
    await drain(provider, _request())

    assert len(primary.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        ProviderUnavailable("upstream 500", provider="P", status_code=500),
        ProviderUnavailable("stream stalled", provider="P", status_code=504, code=errors.STREAM_STALLED),
    ],
    ids=["http-500", "stream-stalled"],
)
async def test_uncommitted_unavailable_cools_down_primary_and_recovers_after_expiry(
    error: ProviderUnavailable,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    primary = _Model("primary", [[error], _answer("primary")])
    fallback = _Model("fallback", [_answer("fallback")])
    provider = _with_fallbacks(primary, fallback)

    await drain(provider, _request())
    assert (len(primary.requests), len(fallback.requests)) == (1, 1)
    assert fallback_stage._COOLDOWN_UNTIL["primary"] == 1000.0 + fallback_stage._UNAVAILABLE_COOLDOWN_SECONDS

    # During cooldown, the next request skips primary and goes straight to fallback.
    now[0] = 1060.0
    await drain(provider, _request())
    assert (len(primary.requests), len(fallback.requests)) == (1, 2)

    # After cooldown expires, primary is probed again and clears cooldown on success.
    now[0] = 1120.0
    events = await drain(provider, _request())
    assert (len(primary.requests), len(fallback.requests)) == (2, 2)
    assert _text(events) == "answer"
    assert "primary" not in fallback_stage._COOLDOWN_UNTIL


@pytest.mark.asyncio
async def test_committed_unavailable_without_reset_does_not_cool_down_primary() -> None:
    primary = _Model(
        "primary",
        [
            [TextDelta("partial"), ProviderUnavailable("dropped mid-stream", provider="P", status_code=503)],
            _answer("primary"),
        ],
    )
    fallback = _Model("fallback", [_answer("fallback")])
    provider = _with_fallbacks(primary, fallback)

    with pytest.raises(ProviderUnavailable):
        await drain(provider, _request())
    assert "primary" not in fallback_stage._COOLDOWN_UNTIL
    assert fallback.requests == []

    await drain(provider, _request())
    assert (len(primary.requests), len(fallback.requests)) == (2, 0)


@pytest.mark.asyncio
async def test_unavailable_explicit_reset_hint_wins_and_default_never_shortens_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [500.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    primary = _Model(
        "primary",
        [[ProviderUnavailable("overloaded", provider="P", status_code=503, retry_after_seconds=600)]],
    )
    provider = _with_fallbacks(primary, _Model("fallback", [_answer("fallback")]))

    await drain(provider, _request())
    assert fallback_stage._COOLDOWN_UNTIL["primary"] == 1100.0

    # A subsequent default cooldown must not shorten the existing longer deadline.
    fallback_stage._remember_reset("primary", ProviderUnavailable("down", provider="P", status_code=500))
    assert fallback_stage._COOLDOWN_UNTIL["primary"] == 1100.0

    # An explicit short hint is respected directly rather than replaced by the default window.
    fallback_stage._remember_reset(
        "short",
        ProviderUnavailable("overloaded", provider="P", status_code=503, retry_after_seconds=15),
    )
    assert fallback_stage._COOLDOWN_UNTIL["short"] == 515.0


@pytest.mark.asyncio
async def test_rate_limited_without_reset_is_probed_again_on_the_next_request() -> None:
    primary = _Model("primary", [[RateLimited("slow down", provider="P", status_code=429)]])
    fallback = _Model("fallback", [_answer("fallback")])
    provider = _with_fallbacks(primary, fallback)

    await drain(provider, _request())
    await drain(provider, _request())

    assert (len(primary.requests), len(fallback.requests)) == (2, 2)
    assert "primary" not in fallback_stage._COOLDOWN_UNTIL


@pytest.mark.asyncio
async def test_every_model_cooling_down_is_still_tried_in_order() -> None:
    primary = _Model("codex", [[_quota(reset_in=3600)], _answer("codex")])
    fallback = _Model("bedrock", [[_quota(reset_in=3600)]])
    provider = _with_fallbacks(primary, fallback)

    with pytest.raises(ProviderError):
        await drain(provider, _request())
    events = await drain(provider, _request())

    assert _text(events) == "answer"
    assert (len(primary.requests), len(fallback.requests)) == (2, 1)


@pytest.mark.asyncio
async def test_a_fallback_whose_context_window_the_request_exceeds_is_skipped() -> None:
    small = _Model("small", [_answer("small")])
    large = _Model("large", [_answer("large")])
    chain = [*_chain(small, context_window=10), *_chain(large)]
    provider = WrappedProvider(
        _Model("primary", [[_quota()]]),
        partial(fallback_stream, model_name="primary", chain=chain, cooldown_key="primary"),
    )

    with capture_logs() as logs:
        await drain(provider, ModelRequest(messages=(Message(role="user", content="long " * 100),)))

    assert (len(small.requests), len(large.requests)) == (0, 1)
    assert [log["model"] for log in logs if log["event"] == "model_fallback_skipped"] == ["small"]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["chat-search", "gemini-cache"])
async def test_tool_free_reply_fails_over_without_sending_the_incompatible_request(
    tmp_path: Path,
    route: Literal["chat-search", "gemini-cache"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request().without_tools()

    def unexpected_send(_request: object) -> Never:
        pytest.fail("The incompatible route must not send a request")

    if route == "chat-search":
        primary = openai_family_adapter(
            {
                "provider": "openai",
                "api": "chat_completions",
                "id": "gpt-6-astra",
                "api_key": "test-key",
                "extra_kwargs": {"request_params": {"web_search_options": {}}},
            },
            tmp_path,
            unexpected_send,
        )
    else:
        monkeypatch.setattr(gemini_wire, "_INLINE_MEDIA_LIMIT_BYTES", 4)
        path = tmp_path / "large.pdf"
        path.write_bytes(b"%PDF-1.7")
        attachment = File(filepath=str(path), mime_type="application/pdf")
        request = replace(request, messages=[replace(request.messages[0], files=[attachment])])
        primary = build_gemini_adapter(
            {
                "provider": "google",
                "id": "gemini-3.1-pro-preview",
                "api_key": "test-key",
                "extra_kwargs": {"cached_content": "cachedContents/example"},
            },
            tmp_path,
            unexpected_send,
        )

    provider = pipeline_provider(primary)
    assert RequestSizer(provider, configured_provider=None).size(request).tokens > 0
    with pytest.raises(ToolFreeRequestUnsupported) as exc:
        await drain(provider, request)
    assert "Configure a tool-free model or fallback" in describe_reply_error(exc.value).summary

    fallback = _Model("fallback", [_answer("fallback", "Draft reply")])
    chained = WrappedProvider(
        provider,
        partial(fallback_stream, model_name=route, chain=_chain(fallback), cooldown_key=route),
    )
    assert _text(await drain(chained, request)) == "Draft reply"
    [sent] = fallback.requests
    assert sent.tool_choice == "none"
    assert sent.tool_free_text
    assert sent.tools == ()
    assert sent.deferred_tools == DeferredTools()
    assert sent.prompt_hold is None
    assert sent.messages[0].files == request.messages[0].files
    assert route not in fallback_stage._COOLDOWN_UNTIL


@pytest.mark.asyncio
async def test_media_fallback_does_not_retry_a_tool_free_refusal() -> None:
    rejection = ToolFreeRequestUnsupported("Native search cannot be disabled", provider="primary")
    primary = _Model("primary", [[rejection], _answer("primary", "Unexpected media retry")])
    fallback = _Model("fallback", [_answer("fallback", "Draft reply")])
    provider = WrappedProvider(
        pipeline_provider(primary),
        partial(fallback_stream, model_name="primary", chain=_chain(fallback), cooldown_key="primary"),
    )
    image = Image(content=b"image data", format="png")
    message = Message(role="user", content="Describe the image", images=[image])
    request = ModelRequest(messages=[message]).without_tools()

    assert _text(await drain(provider, request)) == "Draft reply"
    [attempt], [sent] = primary.requests, fallback.requests
    assert attempt.messages[0].images == sent.messages[0].images == [image]
    assert sent.tool_choice == "none"


@pytest.mark.asyncio
async def test_compaction_summary_stream_is_pinned_even_on_quota() -> None:
    primary = _Model("primary", [[_quota()]])
    fallback = _Model("fallback", [_answer("fallback")])
    with pytest.raises(ProviderError, match="usage limit"):
        await generate_compaction_summary(
            model=_with_fallbacks(primary, fallback),
            summary_input="Conversation.",
            summary_prompt="Summarize.",
            timeout_seconds=10,
            on_usage=None,
        )
    assert not fallback.requests


@pytest.mark.asyncio
async def test_the_run_records_and_publishes_the_model_that_answered() -> None:
    config = Config(
        models={
            "merlin": ModelConfig(provider="openai", id="merlin-id", fallbacks=["bedrock"]),
            "bedrock": ModelConfig(provider="anthropic", id="bedrock-id", display_name="Bedrock", context_window=9000),
        },
    )
    answer = Message(role="assistant", content="hi", meta=MessageMeta(model=ModelProvenance("bedrock-id", "Anthropic")))
    answer.metrics = MessageMetrics(tokens=TokenCounts(input_tokens=3, total_tokens=3))
    fallback = _Model("bedrock", [[TextDelta("hi"), TurnCompleted(message=answer, stop_reason="end")]])

    record = await _persisted_run(_with_fallbacks(_Model("merlin", [[_quota()]]), fallback))
    assert (record.model, record.model_provider, record.model_name) == ("bedrock-id", "Anthropic", "bedrock")
    assert [(entry.id, entry.provider) for entry in (record.metrics.details or {})["model"]] == [
        ("bedrock-id", "Anthropic"),
    ]
    metadata = build_ai_run_metadata_content(
        record=RunRecord(
            run_id="run",
            model=record.model,
            model_provider=record.model_provider,
            model_name=record.model_name,
        ),
        config=config,
        model_name="merlin",
        session_id="session",
        status=RunStatus.completed,
    )[AI_RUN_METADATA_KEY]
    assert metadata["model"] == {
        "config": "bedrock",
        "display_name": "Bedrock",
        "id": "bedrock-id",
        "provider": "Anthropic",
        "fallback_from": "merlin",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("with_usage", [True, False], ids=["with-usage", "without-usage"])
async def test_a_fallback_cut_off_after_output_records_the_fallback(*, with_usage: bool) -> None:
    billed = MessageMetrics(tokens=TokenCounts(input_tokens=100, total_tokens=100))
    steps: list[_Step] = [TextDelta("partial"), _transient()]
    if with_usage:
        steps.insert(0, UsageReported(billed, final=False))
    fallback = _Model("fallback", [steps])

    record = await _persisted_run(
        _with_fallbacks(_Model("primary", [[_quota()]]), fallback),
        raises=ProviderUnavailable,
    )

    assert (record.model, record.model_provider, record.model_name) == ("fallback-id", "fallback-provider", "fallback")
    cut_off = record.messages[-1]
    assert cut_off.meta.model == ModelProvenance("fallback-id", "fallback-provider")
    expected_usage = [("fallback-id", "fallback-provider", 100)] if with_usage else []
    assert [
        (entry.id, entry.provider, entry.tokens.input_tokens)
        for entry in (record.metrics.details or {}).get("model", [])
    ] == expected_usage


def _broken_build() -> _Model:
    msg = "the claude_code extra is not installed"
    raise RuntimeError(msg)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [ModelStageError("No inputs"), ProviderUnavailable("No inputs", provider="test"), TypeError("Unsortable inputs")],
)
async def test_an_answer_survives_if_its_request_cannot_be_identified(error: Exception) -> None:
    """The fallback already answered, so a failing stage projection neither loses the reply nor asks another model."""

    def inputs(_inner: ModelProvider, _request: ModelRequest) -> Never:
        raise error

    spare, unused = _Model("spare", [_answer("spare")]), _Model("unused", [_answer("unused")])
    staged = WrappedProvider(
        spare,
        lambda inner, request: inner.stream(request),
        RequestProjection(lambda _inner, request: request, inputs),
    )
    chain = [ChainModel("spare", None, lambda: staged, "spare"), *_chain(unused)]
    provider = WrappedProvider(
        _Model("primary", [[_quota()]]),
        partial(fallback_stream, model_name="primary", chain=chain, cooldown_key="primary"),
    )

    events = await drain(provider, _request())

    assert _text(events) == "answer"
    [turn] = [event for event in events if isinstance(event, TurnCompleted)]
    assert (turn.message.meta.fallback_model, turn.message.meta.request_identity) == ("spare", None)
    assert (len(spare.requests), len(unused.requests)) == (1, 0)


@pytest.mark.asyncio
async def test_a_fallback_that_cannot_be_built_is_skipped_and_the_real_failure_stays() -> None:
    good = _Model("good", [_answer("good")])
    chain = [ChainModel("broken", None, _broken_build, "broken"), *_chain(good)]
    provider = WrappedProvider(
        _Model("primary", [[_quota()]]),
        partial(fallback_stream, model_name="primary", chain=chain, cooldown_key="primary"),
    )

    with capture_logs() as logs:
        events = await drain(provider, _request())

    assert _text(events) == "answer"
    assert len(good.requests) == 1
    [skipped] = [log for log in logs if log["event"] == "model_fallback_skipped"]
    assert (skipped["model"], skipped["reason"], skipped["error_type"]) == ("broken", "unavailable", "RuntimeError")

    only_broken = WrappedProvider(
        _Model("primary", [[_quota()]]),
        partial(
            fallback_stream,
            model_name="primary",
            chain=[ChainModel("broken", None, _broken_build, "broken")],
            cooldown_key="primary",
        ),
    )
    with pytest.raises(ProviderError, match="usage limit"):
        await drain(only_broken, _request())


@pytest.mark.asyncio
async def test_refusal_advances_to_next_authored_route_before_a_cooling_primary() -> None:
    primary = _Model("primary", [[_quota(reset_in=3600)], _answer("primary", "must not run")])
    first_fallback = _Model(
        "fb1",
        [_answer("fb1", "first ok"), [ModelSafeguardRefusal(provider="F1", usage=MessageMetrics())]],
    )
    second_fallback = _Model("fb2", [_answer("fb2", "must not run")])
    provider = _with_fallbacks(primary, first_fallback, second_fallback)

    await drain(provider, _request())
    events = await drain(provider, _request())
    assert _text(events) == "must not run"
    assert (len(primary.requests), len(first_fallback.requests), len(second_fallback.requests)) == (1, 2, 1)


@pytest.mark.asyncio
async def test_a_success_keeps_a_cooldown_a_concurrent_request_set_meanwhile() -> None:
    def concurrent_failure() -> None:
        fallback_stage._COOLDOWN_UNTIL["primary"] = time.monotonic() + 3600

    primary = _Model("primary", [[concurrent_failure, *_answer("primary")]])

    await drain(_with_fallbacks(primary, _Model("fallback", [_answer("fallback")])), _request())

    assert "primary" in fallback_stage._COOLDOWN_UNTIL


@pytest.mark.asyncio
async def test_a_rate_limit_fails_over_only_once_the_retry_stage_gave_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    adapter = _Model("primary", [[RateLimited("slow down", provider="P", status_code=429)]])
    fallback = _Model("fallback", [_answer("fallback")])
    chain = partial(fallback_stream, model_name="primary", chain=_chain(fallback), cooldown_key="primary")

    events = await drain(WrappedProvider(pipeline_provider(adapter), chain), _request())

    assert _text(events) == "answer"
    # One request and the retry stage's four reissues, then the fallback.
    assert (len(adapter.requests), len(fallback.requests)) == (5, 1)


# --- The chain a configured model gets ---------------------------------------------------------------------------


@pytest.fixture
def runtime_paths(tmp_path: Path) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    return resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})


def _synthetic(*, fallbacks: list[str] | None = None, levels: list[str] | None = None) -> ModelConfig:
    reasoning = {"levels": levels, "default": levels[0]} if levels else None
    return ModelConfig.model_validate(
        {"provider": "synthetic", "id": "lorem", "fallbacks": fallbacks or [], "reasoning": reasoning},
    )


def test_a_fallback_brings_its_own_chain_right_after_it(runtime_paths: RuntimePaths) -> None:
    config = Config(
        models={
            "merlin": _synthetic(fallbacks=["codex", "bedrock"]),
            "codex": _synthetic(fallbacks=["kimi", "bedrock"]),
            "kimi": _synthetic(),
            "bedrock": _synthetic(),
        },
    )

    assert [model.name for model in _fallback_chain(config, runtime_paths, "merlin", binding=None)] == [
        "codex",
        "kimi",
        "bedrock",
    ]
    assert _fallback_chain(config, runtime_paths, "kimi", binding=None) == ()


def test_only_a_model_with_fallbacks_gets_the_fallback_stage(runtime_paths: RuntimePaths) -> None:
    config = Config(models={"merlin": _synthetic(fallbacks=["codex"]), "codex": _synthetic()})

    chained = build_model_provider(config, runtime_paths, "merlin")
    plain = build_model_provider(config, runtime_paths, "codex")
    pinned = build_single_model_provider(config, runtime_paths, "merlin")

    assert isinstance(chained, WrappedProvider)
    assert cast("partial[object]", chained.stage).func is connectivity_retry_stream
    assert _find_fallback_stage(chained) is not None
    assert isinstance(plain, WrappedProvider)
    assert cast("partial[object]", plain.stage).func is connectivity_retry_stream
    assert _find_fallback_stage(plain) is None
    assert isinstance(pinned, WrappedProvider)
    assert cast("partial[object]", pinned.stage).func is connectivity_retry_stream
    assert _find_fallback_stage(pinned) is None
    [codex] = _fallback_chain(config, runtime_paths, "merlin", binding=None)
    assert codex.build() is codex.build()


def test_a_fallback_keeps_the_reasoning_level_only_when_it_offers_it(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[str] = []
    monkeypatch.setattr(
        "mindroom.providers.registry._build_single_provider",
        lambda _config, _paths, reference, **_kwargs: built.append(reference),
    )
    config = Config(
        models={
            "merlin": _synthetic(fallbacks=["codex", "bedrock"], levels=["medium", "high"]),
            "codex": _synthetic(levels=["low", "high"]),
            "bedrock": _synthetic(levels=["low"]),
        },
    )

    for model in _fallback_chain(config, runtime_paths, "merlin@high", binding=None):
        model.build()

    assert built == ["codex@high", "bedrock"]


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ({"a": {"fallbacks": ["missing"]}}, "models.a.fallbacks: unknown model 'missing'"),
        ({"a": {"fallbacks": ["a"]}}, "models.a.fallbacks must not name the model itself"),
        ({"a": {"fallbacks": ["b", "b"]}, "b": {}}, "models.a.fallbacks must not repeat a model"),
        ({"a": {"fallbacks": ["b"]}, "b": {"fallbacks": ["c"]}, "c": {"fallbacks": ["a"]}}, "a -> b -> c -> a"),
        ({"a": {"fallbacks": ["b@high"]}, "b": {"reasoning": {"levels": ["high"], "default": "high"}}}, "unknown"),
    ],
    ids=["unknown", "self", "repeated", "cycle", "level-reference"],
)
def test_invalid_fallbacks_fail_config_load(models: dict[str, dict[str, object]], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        Config(models={name: {"provider": "synthetic", "id": "lorem", **fields} for name, fields in models.items()})


# --- Codex's usage limit ------------------------------------------------------------------------------------------


def _codex_429(body: dict[str, object]) -> openai.OpenAIError:
    request = httpx2.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    return openai.RateLimitError("Error code: 429", response=httpx2.Response(429, request=request), body=body)


def _codex_stream_error(body: dict[str, object]) -> openai.OpenAIError:
    request = httpx2.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    return openai.APIError("The usage limit has been reached", request=request, body=body)


@pytest.mark.parametrize(
    ("make_error", "reset", "expected_seconds"),
    [
        (_codex_429, {"resets_in_seconds": 7200}, 7200),
        (_codex_429, {"resets_at": "now+7200"}, 7200),
        (_codex_stream_error, {"resets_in_seconds": 1800}, 1800),
    ],
    ids=["resets-in", "resets-at", "stream-api-error"],
)
def test_codex_usage_limit_is_quota_exhausted_until_its_reset(
    make_error: Callable[[dict[str, object]], openai.OpenAIError],
    reset: dict[str, object],
    expected_seconds: int,
) -> None:
    if reset.get("resets_at") == "now+7200":
        reset = {"resets_at": int(time.time()) + 7200}
    body = {"type": "usage_limit_reached", "message": "The usage limit has been reached", **reset}

    error = provider_error(make_error(body), provider="Codex")

    assert type(error) is ProviderError
    assert error.code == QUOTA_EXHAUSTED
    assert not error.retryable
    assert error.retry_after_seconds == pytest.approx(expected_seconds, abs=5)
    assert fails_over(error)


def test_codex_usage_limit_wording_alone_is_quota_exhausted() -> None:
    error = classify_provider_error("The usage limit has been reached", provider="Codex", status_code=429)

    assert error.code == QUOTA_EXHAUSTED


@pytest.mark.asyncio
async def test_native_deferred_tools_are_stripped_for_non_native_bedrock_fallback() -> None:
    """A Bedrock Claude fallback never receives native tool_search or defer_loading, while keeping the tool callable."""
    primary = _Model("opus", [[_quota()]], capabilities=Capabilities(native_tool_search=True))
    fallback = _Model("bedrock-opus", [_answer("bedrock-opus")], capabilities=Capabilities(native_tool_search=False))
    tool = ToolSpec(
        name="web_search",
        description="Search the web",
        parameters={"type": "object", "properties": {}},
        strict=False,
    )
    request = _request(tools=(tool,), deferred_tools=DeferredTools(names=frozenset({"web_search"}), portable=False))

    await drain(_with_fallbacks(primary, fallback), request)

    [sent] = fallback.requests
    assert sent.deferred_tools == DeferredTools()
    assert [spec.name for spec in sent.tools] == ["web_search"]
    wire_body = prepare_request_body(
        {
            "model": "anthropic.claude-opus-5-5",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"name": "web_search", "description": "Search the web", "input_schema": tool.parameters}],
        },
        system=(),
        route="bedrock_claude",
        deferred_tool_names=sent.deferred_tools.names,
        tool_choice=None,
        extended_cache_time=False,
        cache_system_prompt=False,
    )
    tool_types = [item.get("type") for item in wire_body["tools"]]
    assert not any(tool_type and "tool_search" in tool_type for tool_type in tool_types)
    assert all("defer_loading" not in item for item in wire_body["tools"])
    assert [item["name"] for item in wire_body["tools"]] == ["web_search"]


@pytest.mark.asyncio
@pytest.mark.parametrize("restart", [False, True])
async def test_portable_replay_works_when_primary_recovers_after_fallback_tool_call(*, restart: bool) -> None:
    """When fallback B stores a Responses tool-call turn and primary A recovers, A keeps its own checkpoint but never reuses B's state."""
    native = NativeCompactionReplay(route="openai-a", threshold=50_000)
    older_user = Message(role="user", content="earlier turn before checkpoint")
    primary_checkpoint = Message(
        role="assistant",
        content="earlier answer",
        meta=MessageMeta(
            model=ModelProvenance("gpt-6", "OpenAI"),
            native_compaction={
                "route": native.route,
                "threshold": native.threshold,
                "items": [{"type": "compaction", "id": "cmp_a", "encrypted_content": "checkpoint-from-a"}],
            },
        ),
    )
    user = Message(role="user", content="check weather")
    call = {
        "id": "fc_b",
        "call_id": "call_b",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city": "NYC"}'},
    }
    fallback_msg = Message(
        role="assistant",
        tool_calls=[call],
        meta=MessageMeta(model=ModelProvenance("gpt-6", "OpenAI"), encrypted_replay_reset="openrouter"),
        provider_data={
            "response_id": "resp_project_b",
            "mindroom_response_stored": True,
            "mindroom_conversation_sha256": ConversationDigest().through([older_user, primary_checkpoint, user]),
            RESPONSE_OUTPUT_KEY: [
                {"type": "reasoning", "id": "rs_b", "encrypted_content": "cipher-from-b", "summary": []},
                {
                    "type": "function_call",
                    "id": "fc_b",
                    "call_id": "call_b",
                    "name": "weather",
                    "arguments": '{"city": "NYC"}',
                },
            ],
        },
    )
    primary = _Model("project-a", [[_transient()], _answer("project-a", "Sunny.")])
    fallback = _Model("project-b", [[TurnCompleted(message=fallback_msg, stop_reason="tool_use")]])
    provider = _with_fallbacks(primary, fallback)

    first_events = await drain(
        provider,
        ModelRequest(messages=(older_user, primary_checkpoint, user), native_compaction=native),
    )
    first_turn = first_events[-1]
    assert isinstance(first_turn, TurnCompleted)
    assert first_turn.message.meta.fallback_model == "project-b"

    # Expire primary A's unavailability cooldown so the follow-up turn probes A again.
    fallback_stage._COOLDOWN_UNTIL["project-a"] = time.monotonic() - 1
    replayed = Message.from_dict(first_turn.message.to_dict()) if restart else first_turn.message
    tool_result = Message(role="tool", tool_call_id="call_b", content="72F sunny")
    await drain(
        provider,
        ModelRequest(
            messages=(older_user, primary_checkpoint, user, replayed, tool_result),
            native_compaction=native,
        ),
    )

    second_request = primary.requests[1]
    assert second_request.portable_replay is True
    assert second_request.native_compaction == native
    wire = ResponsesWire(
        route="openai",
        store=True,
        explicit_breakpoint=False,
        default_instructions=None,
        reset_scope="openrouter",
    )
    body = responses_request_kwargs(
        model_id="gpt-6",
        request=second_request,
        settings=ResponsesSettings(),
        wire=wire,
        provider="OpenAI",
    )
    assert "previous_response_id" not in body
    assert body["context_management"] == [{"type": "compaction", "compact_threshold": 50_000}]
    assert any(
        item.get("type") == "compaction" and item.get("encrypted_content") == "checkpoint-from-a"
        for item in body["input"]
        if isinstance(item, dict)
    )
    assert not any(item.get("encrypted_content") == "cipher-from-b" for item in body["input"] if isinstance(item, dict))
    assert any(item.get("type") == "function_call" and item.get("call_id") == "call_b" for item in body["input"])
    assert any(item.get("type") == "function_call_output" and item.get("call_id") == "call_b" for item in body["input"])


@pytest.mark.asyncio
async def test_openrouter_chat_fallback_strips_encrypted_and_signed_reasoning_details() -> None:
    """OpenRouter Chat strips foreign signed/encrypted reasoning while preserving each candidate's own."""

    def _or_turn(tag: str, call_id: str) -> tuple[list[dict[str, object]], Message]:
        details: list[dict[str, object]] = [
            {"type": "reasoning.encrypted", "format": "openai-responses-v1", "index": 0, "data": f"sealed-{tag}"},
            {
                "type": "reasoning.text",
                "format": "anthropic-claude-v1",
                "index": 1,
                "text": f"Signed {tag.upper()}",
                "signature": f"sig-{tag}",
            },
            {
                "type": "reasoning.summary",
                "format": "openai-responses-v1",
                "index": 2,
                "summary": f"Summary {tag.upper()}",
            },
        ]
        msg = Message(
            role="assistant",
            content=f"Checking {tag.upper()}.",
            tool_calls=[{"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
            provider_data={"reasoning_details": details},
        )
        return details, msg

    def _or_chat_kwargs(sent: ModelRequest) -> dict[str, object]:
        return chat_request_kwargs(
            model_id="openai/gpt-6",
            messages=sent.messages,
            tools=(),
            tool_choice=None,
            output_schema=None,
            structured_output="native",
            settings=ChatSettings(),
            wire=ChatWire(route="openrouter", system_role="system"),
            provider="OpenRouter",
            fallback_model=sent.fallback_model,
        )

    a_details, a_turn = _or_turn("a", "call_1")
    b_details, b_tool_turn = _or_turn("b", "call_2")
    primary = _Model("or-a", [[_transient()], _answer("or-a", "recovered")])
    fallback = _Model("or-b", [[TurnCompleted(message=b_tool_turn, stop_reason="tool_use")], _answer("or-b", "done")])
    provider = _with_fallbacks(primary, fallback)

    # Turn 1: primary fails -> fallback B answers with its own signed reasoning (stamped fallback_model="or-b").
    t1_messages = (
        Message(role="user", content="hi"),
        a_turn,
        Message(role="tool", tool_call_id="call_1", content="r1"),
    )
    t1_events = await drain(provider, ModelRequest(messages=t1_messages))
    b_saved = t1_events[-1]
    assert isinstance(b_saved, TurnCompleted)
    assert b_saved.message.meta.fallback_model == "or-b"

    # Turn 2a: fallback B continues its own tool call -> strips A's foreign signed reasoning, keeps B's own.
    t2_messages = (*t1_messages, b_saved.message, Message(role="tool", tool_call_id="call_2", content="r2"))
    await drain(provider, ModelRequest(messages=t2_messages))
    sent_to_b = fallback.requests[1]
    assert (sent_to_b.strip_encrypted_replay, sent_to_b.fallback_model) == (True, "or-b")
    b_messages = cast("list[dict[str, object]]", _or_chat_kwargs(sent_to_b)["messages"])
    assert b_messages[1]["reasoning_details"] == [a_details[2]]
    assert b_messages[3]["reasoning_details"] == b_details
    assert [call["id"] for call in cast("list[dict[str, object]]", b_messages[1]["tool_calls"])] == ["call_1"]
    assert [call["id"] for call in cast("list[dict[str, object]]", b_messages[3]["tool_calls"])] == ["call_2"]

    # Turn 2b: primary A recovers after cooldown -> keeps A's own signed reasoning, strips B's foreign signed reasoning.
    fallback_stage._COOLDOWN_UNTIL["or-a"] = time.monotonic() - 1
    await drain(provider, ModelRequest(messages=t2_messages))
    sent_to_a = primary.requests[1]
    assert (sent_to_a.strip_encrypted_replay, sent_to_a.fallback_model) == (False, None)
    a_messages = cast("list[dict[str, object]]", _or_chat_kwargs(sent_to_a)["messages"])
    assert a_messages[1]["reasoning_details"] == a_details
    assert a_messages[3]["reasoning_details"] == [b_details[2]]


@pytest.mark.asyncio
async def test_same_id_backup_account_and_level_metadata() -> None:
    """Exact configured references survive same-ID accounts and @level references."""
    config = Config(
        models={
            "gpt": ModelConfig(provider="openai", id="gpt-6", api_key="key-a", fallbacks=["gpt-backup"]),
            "gpt-backup": ModelConfig(
                provider="openai",
                id="gpt-6",
                api_key="key-b",
                display_name="Backup org",
            ),
            "opus": ModelConfig(
                provider="anthropic",
                id="claude-opus-5-6",
                reasoning=ReasoningConfig(levels=["medium", "xhigh"], default="medium"),
                fallbacks=["backup"],
            ),
            "backup": ModelConfig(
                provider="anthropic",
                id="claude-opus-5-6",
                display_name="Backup",
                reasoning=ReasoningConfig(levels=["medium", "xhigh"], default="medium"),
            ),
        },
    )

    # 1. Same-ID backup account stamps exact backup reference and fallback_from.
    primary = _Model("gpt", [[_quota()]])
    primary.identity = ModelIdentity(id="gpt-6", provider="OpenAI")
    backup = _Model(
        "gpt-backup",
        [
            [
                TextDelta("from backup"),
                TurnCompleted(
                    message=Message(
                        role="assistant",
                        content="from backup",
                        meta=MessageMeta(model=ModelProvenance("gpt-6", "OpenAI")),
                    ),
                    stop_reason="end",
                ),
            ],
        ],
    )
    backup.identity = ModelIdentity(id="gpt-6", provider="OpenAI")
    record = await _persisted_run(_with_fallbacks(primary, backup), run_id="r1", session_id="s1")
    assert record.model_name == "gpt-backup"
    metadata = build_ai_run_metadata_content(
        record=RunRecord(
            run_id="r1",
            model=record.model,
            model_provider=record.model_provider,
            model_name=record.model_name,
        ),
        config=config,
        model_name="gpt",
        session_id="s1",
        status=RunStatus.completed,
    )[AI_RUN_METADATA_KEY]
    assert metadata["model"] == {
        "config": "gpt-backup",
        "display_name": "Backup org",
        "id": "gpt-6",
        "provider": "OpenAI",
        "fallback_from": "gpt",
    }

    # 2. @level preserved on fallback metadata.
    level_meta = build_ai_run_metadata_content(
        record=RunRecord(run_id="r2", model="claude-opus-5-6", model_provider="Anthropic", model_name="backup@xhigh"),
        config=config,
        model_name="opus@xhigh",
        session_id="s1",
        status=RunStatus.completed,
    )[AI_RUN_METADATA_KEY]
    assert level_meta["model"] == {
        "config": "backup@xhigh",
        "display_name": "Backup (xhigh)",
        "id": "claude-opus-5-6",
        "provider": "Anthropic",
        "fallback_from": "opus@xhigh",
    }


def _cooldown_config(**overrides: object) -> Config:
    primary: dict[str, object] = {
        "provider": "openai",
        "id": "gpt-6",
        "api_key": "k",
        "host": "https://a.example",
        "fallbacks": ["bad-cred"],
        **overrides,
    }
    return Config(
        models={
            "default": ModelConfig.model_validate(primary),
            "bad-cred": ModelConfig(provider="openai", id="gpt-6", api_key="env:MISSING_CRED"),
        },
    )


@pytest.mark.asyncio
async def test_cooldown_ownership_committed_reset_and_max_deadline(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cooldowns isolate replaced routes/keys, remember committed resets, and never shorten."""
    # 1. Pure in-memory cooldown key rotates when provider, id, or host changes and performs no credential reads.
    from mindroom.providers import registry as provider_registry  # noqa: PLC0415

    configs = (
        _cooldown_config(),
        _cooldown_config(host="https://b.example"),
        _cooldown_config(id="gpt-6-mini"),
        _cooldown_config(provider="openrouter"),
    )
    store_reads: list[str] = []
    real_dashboard_key = model_with_dashboard_key

    def _track_dashboard_key(name: str, cfg: ModelConfig, paths: RuntimePaths) -> ModelConfig:
        store_reads.append(name)
        return real_dashboard_key(name, cfg, paths)

    monkeypatch.setattr(provider_registry, "model_with_dashboard_key", _track_dashboard_key)
    keys = []
    for cfg in configs:
        stage = _find_fallback_stage(build_model_provider(cfg, runtime_paths, "default"))
        assert stage is not None
        keys.append(stage.keywords["cooldown_key"])
    assert len(set(keys)) == 4
    assert "bad-cred" not in store_reads

    # 2. Committed quota failure still records cooldown (without replaying), and a shorter hint never shortens it.
    primary = _Model("primary", [[TextDelta("partial"), _quota(reset_in=3600)], _answer("primary")])
    fallback = _Model("fallback", [_answer("fallback")])
    provider = _with_fallbacks(primary, fallback)
    with pytest.raises(ProviderError):
        await drain(provider, _request())
    assert fallback.requests == []
    long_until = fallback_stage._COOLDOWN_UNTIL["primary"]
    fallback_stage._remember_reset("primary", _quota(reset_in=30))
    assert fallback_stage._COOLDOWN_UNTIL["primary"] == long_until
    await drain(provider, _request())
    assert (len(primary.requests), len(fallback.requests)) == (1, 1)


@pytest.mark.asyncio
async def test_build_model_provider_enforces_exact_level_on_budget_fallback(
    runtime_paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """free@high with budgets.fallback_model=paid@low blocks paid@high, while free@low allows paid@low."""
    from mindroom.providers import registry as provider_registry  # noqa: PLC0415
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity  # noqa: PLC0415

    config = Config(
        models={
            "free": ModelConfig(
                provider="openai",
                id="free-m",
                api_key="k",
                reasoning=ReasoningConfig(levels=["low", "high"], default="low"),
                fallbacks=["paid"],
            ),
            "paid": ModelConfig(
                provider="openai",
                id="paid-m",
                api_key="k",
                pricing=ModelPricing(input=5, output=25),
                reasoning=ReasoningConfig(levels=["low", "high"], default="low"),
            ),
        },
        budgets=BudgetsConfig(fallback_model="paid@low", monthly_limit_usd=0),
    )
    calls: list[str] = []

    def _build_fake(_cfg: Config, _paths: RuntimePaths, ref: str, **_kw: object) -> _Model:
        if ref.startswith("free"):
            return _Model(ref, [[_quota()]])
        return _Model(ref, [[partial(calls.append, ref), *_answer(ref, f"answered:{ref}")]])

    monkeypatch.setattr(provider_registry, "_build_single_provider", _build_fake)
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@alice:localhost",
        room_id="!r:localhost",
        thread_id=None,
        resolved_thread_id=None,
        session_id="s1",
    )

    high_provider = build_model_provider(config, runtime_paths, "free@high", execution_identity=identity)
    with pytest.raises(ProviderError):
        await drain(high_provider, _request())
    assert calls == []

    low_provider = build_model_provider(config, runtime_paths, "free@low", execution_identity=identity)
    events = await drain(low_provider, _request())
    assert _text(events) == "answered:paid@low"
    assert calls == ["paid@low"]


def test_named_codex_fallbacks_traverse_all_configured_routes_across_api_hops() -> None:
    named = {"provider": "codex", "id": "one-upstream", "extra_kwargs": {"auth_scope": "user", "connection": "work"}}
    config = Config(
        models={
            "work": ModelConfig(**named, fallbacks=["api", "work_alias"]),
            "work_alias": ModelConfig(**named),
            "personal": ModelConfig(**(named | {"extra_kwargs": {"auth_scope": "user", "connection": "personal"}})),
            "default": ModelConfig(provider="codex", id="one-upstream", extra_kwargs={"auth_scope": "user"}),
            "shared": ModelConfig(provider="codex", id="one-upstream"),
            "api": ModelConfig(provider="openai", id="approved", fallbacks=["personal", "default", "shared"]),
        },
    )
    assert config.fallback_references("work") == ["api", "personal", "default", "shared", "work_alias"]
    assert config.fallback_references("api") == ["personal", "default", "shared"]
