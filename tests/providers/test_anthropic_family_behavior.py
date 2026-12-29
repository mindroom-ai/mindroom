"""Behavior of the owned Claude adapter beyond the goldens: settings, events, stop reasons, errors, overrides, replay."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal
from unittest.mock import AsyncMock, Mock

import anthropic
import boto3.session
import google.auth
import google.auth.exceptions
import httpx
import httpx2
import pytest
from google.oauth2.credentials import Credentials
from pydantic import BaseModel
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import EMPTY_REQUEST, LoopHooks
from mindroom.budgets.pricing import model_prices
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing, ModelPricingTier
from mindroom.constants import resolve_runtime_paths
from mindroom.error_handling import describe_reply_error
from mindroom.history.message_content import project_history_media_for_replay
from mindroom.history.request_size import RequestSizer
from mindroom.history.summary_fork import SummaryFork, prepare_fork_request
from mindroom.llm.errors import (
    MISSING_API_KEY,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    WarmCacheUnavailableError,
)
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, Audio, File, Image
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import PRUNED_MEDIA_FOLLOW_UP_TEXT, Message
from mindroom.llm.prompt_cache import PromptCacheStatus, assess_request_prompt_cache
from mindroom.llm.provider import (
    ModelRequest,
    ProviderCallSink,
    ReasoningDelta,
    RequestOverrides,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    ToolSpec,
    TurnCompleted,
    UsageReported,
    complete,
)
from mindroom.llm.request_context import bind_request_headers
from mindroom.llm.request_identity import is_v2_stamp, request_prefixes
from mindroom.llm.usage import MessageMetrics, RunMetrics, TokenCounts
from mindroom.loop_hooks import _prune_in_turn_tool_images_hook
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, native_compaction_route
from mindroom.providers.anthropic import messages as claude_messages
from mindroom.providers.anthropic.messages import build_provider
from mindroom.providers.anthropic.settings import parse_claude_settings
from mindroom.providers.anthropic.wire import (
    checks_thinking_prefix,
    supports_forced_tool_use,
    supports_prefill,
    supports_structured_outputs,
    supports_thinking_binding,
)
from mindroom.providers.pipeline import fallback as fallback_stage
from mindroom.providers.pipeline import remote_media
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.token_counting.counts import count
from mindroom.tool_system.tool_function import ToolValue
from mindroom.usage.settlement import price_provider_calls, price_run_usage
from tests.agent_loop.helpers import run_loop, spec, toolkit
from tests.providers.anthropic_family_support import (
    CLAUDE_USAGE,
    ROUTE_CONFIGS,
    claude_events,
    claude_message,
    claude_turn,
    isolated_provider_environment,
    native_settings,
    provider_for,
    route_provider,
    sse_reply,
)
from tests.providers.bare_adapter import patch_turn_clock
from tests.providers.golden_support import (
    Wire,
    claude_stream_events,
    hide_provider_environment,
    pipeline_provider,
    sse_response,
)
from tests.providers.openai_family_support import openai_family_adapter

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.usage import ProviderCall
    from mindroom.providers.anthropic.settings import ClaudeRouteKind

# Sonnet 5.6, the model these tests default to, asks the Anthropic and Vertex routes to drop stale replayed thinking.
_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
_DROP_STALE = {"prefix_mismatch_behavior": "drop_block"}

_OPAQUE_BEDROCK_ARN = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude-haiku-4-5"


def _user(text: str = "Hello") -> list[Message]:
    return [Message(role="system", content="Be brief."), Message(role="user", content=text)]


def test_unknown_extra_kwargs_are_rejected_with_the_accepted_keys() -> None:
    """Dropped Agno features and another route's keys fail at construction and name what is accepted."""
    with pytest.raises(ValueError, match=r"skills.*Accepted keys: .*cache_system_prompt") as skills:
        parse_claude_settings("anthropic", "claude-sonnet-5-6", {"skills": [{"type": "anthropic", "skill_id": "pptx"}]})
    assert "mcp_servers" not in str(skills.value)
    with pytest.raises(ValueError, match="project_id"):
        parse_claude_settings("anthropic", "claude-sonnet-5-6", {"project_id": "p"})
    assert (
        parse_claude_settings("vertexai_claude", "claude-sonnet-5-6", {"project_id": "p", "region": "global"}).region
        == "global"
    )
    settings = parse_claude_settings(
        "bedrock_claude",
        "anthropic.claude-sonnet-5-5",
        {"aws_region": "us-east-1", "cache_system_prompt": False},
    )
    assert (settings.aws_region, settings.cache_system_prompt, settings.extended_cache_time) == (
        "us-east-1",
        False,
        True,
    )
    assert settings.max_tokens == 8192
    assert settings.timeout is None
    assert parse_claude_settings("anthropic", "claude-sonnet-5-6", {"timeout": 120.0}).timeout == 120.0


def test_cache_control_is_read_from_the_effective_top_level_body() -> None:
    """Raw cache control can be replaced or cleared by ``extra_body``."""
    short = {"type": "ephemeral"}
    long = {**short, "ttl": "1h"}
    settings = parse_claude_settings("anthropic", "claude-sonnet-5-6", {"request_params": {"cache_control": long}})
    assert settings.effective_cache_control() == long
    for value in (short, None):
        params = {"cache_control": long, "extra_body": {"cache_control": value}}
        assert replace(settings, request_params=params).effective_cache_control() == value


def test_empty_default_headers_replace_client_params_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """An explicit empty header map also suppresses betas from the client defaults."""
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    settings = parse_claude_settings(
        "anthropic",
        "claude-sonnet-5-6",
        {"default_headers": {}, "client_params": {"default_headers": {"Anthropic-Beta": "mcp-client-2025-04-04"}}},
    )
    assert settings.authored_default_headers("anthropic") == {}
    assert settings.authored_beta_options(settings.authored_default_headers("anthropic")) == ({}, [])


@pytest.mark.parametrize(
    ("route", "provider_label", "structured_output", "native_tool_search"),
    [
        ("anthropic", "Anthropic", "native", True),
        ("vertexai_claude", "VertexAI", "json_mode", True),
        ("bedrock_claude", "AwsBedrock", "json_mode", False),
    ],
)
def test_identity_and_capabilities_per_route(
    tmp_path: Path,
    route: str,
    provider_label: str,
    structured_output: str,
    native_tool_search: bool,
) -> None:
    """Identity strings stay what stored runs and usage rows carry, and capabilities replace class probes."""
    provider = route_provider(route, tmp_path, Wire(sse_reply([])))
    assert provider.identity.provider == provider_label
    capabilities = provider.capabilities
    assert capabilities.structured_output == structured_output
    assert capabilities.native_tool_search is native_tool_search
    assert capabilities.omitted_media == frozenset({"audio", "video"})
    assert capabilities.provider_default_sampling is True
    assert capabilities.native_compaction is (route != "bedrock_claude")


@pytest.mark.asyncio
async def test_stream_reports_start_usage_deltas_tool_calls_and_the_finished_message(tmp_path: Path) -> None:
    """Partial usage comes first and again with the message delta, and the turn ends with the parsed message."""
    wire = Wire(
        sse_reply(
            [
                {"type": "thinking", "thinking": "Check first.", "signature": "sig"},
                {"type": "text", "text": "Looking it up."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
            ],
            stop_reason="tool_use",
        ),
    )
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"thinking": {"type": "adaptive"}})
    tools = [
        ToolSpec(
            name="get_weather",
            description="Forecast.",
            parameters={"type": "object", "properties": {}},
            strict=None,
        ),
    ]
    streamed = await claude_events(provider, ModelRequest(messages=_user(), tools=tools))

    # Block starts, the signature delta, and the tool-call argument piece show up as provider activity.
    events = [event for event in streamed if not isinstance(event, StreamProgress)]
    assert len(streamed) - len(events) >= 3
    assert isinstance(events[0], UsageReported)
    assert events[0].final is False
    assert (
        events[0].usage.tokens.input_tokens,
        events[0].usage.tokens.output_tokens,
        events[0].usage.tokens.cache_read_tokens,
    ) == (
        40,
        1,
        5,
    )
    assert events[1] == ReasoningDelta("Check first.")
    assert events[2] == TextDelta("Looking it up.")
    assert events[3] == ToolCallReady(
        {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
    )
    delta_usage, final_usage, completed = events[4], events[5], events[6]
    assert isinstance(delta_usage, UsageReported)
    assert (delta_usage.final, delta_usage.usage.tokens.input_tokens, delta_usage.usage.tokens.output_tokens) == (
        False,
        40,
        9,
    )
    assert isinstance(final_usage, UsageReported)
    assert final_usage.final is True
    for report in (events[0], delta_usage, final_usage):
        assert report.request_tokens == (report.usage.tokens,)
    assert isinstance(completed, TurnCompleted)
    assert completed.stop_reason == "tool_use"
    message = completed.message
    assert final_usage.usage is message.metrics
    assert (
        message.metrics.tokens.input_tokens,
        message.metrics.tokens.output_tokens,
        message.metrics.tokens.total_tokens,
    ) == (40, 9, 49)
    assert (message.metrics.tokens.cache_read_tokens, message.metrics.tokens.cache_write_tokens) == (5, 3)
    assert message.metrics.context == TokenCounts(input_tokens=40, cache_read_tokens=5, cache_write_tokens=3)
    assert message.metrics.duration is not None
    assert message.metrics.time_to_first_token is not None
    assert message.content == "Looking it up."
    assert message.reasoning_content == "Check first."
    assert message.tool_calls == [events[3].call]
    assert message.provider_data == {
        "claude_blocks": [
            {"type": "thinking", "thinking": "Check first.", "signature": "sig"},
            {"type": "text", "text": "Looking it up."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    assert message.meta == MessageMeta(
        model=ModelProvenance("claude-sonnet-5-6", "Anthropic"),
        native_compaction=None,
    )
    assert wire.body()["thinking"] == {"type": "adaptive", "block_binding": _DROP_STALE}


@pytest.mark.asyncio
async def test_a_reply_stores_every_thinking_block_joined(tmp_path: Path) -> None:
    """A reply's text joins its text blocks, its reasoning its thinking blocks, and its redacted reasoning the rest."""
    blocks = [
        {"type": "thinking", "thinking": "First. ", "signature": "sig-1"},
        {"type": "redacted_thinking", "data": "redacted-1"},
        {"type": "text", "text": "Half "},
        {"type": "thinking", "thinking": "Second.", "signature": "sig-2"},
        {"type": "redacted_thinking", "data": "redacted-2"},
        {"type": "text", "text": "done."},
    ]
    provider = route_provider(
        "anthropic",
        tmp_path,
        Wire(sse_reply(blocks)),
        extra_kwargs={"thinking": {"type": "adaptive"}},
    )

    message = (await claude_turn(provider, ModelRequest(messages=_user()))).message

    assert (message.reasoning_content, message.redacted_reasoning_content) == ("First. Second.", "redacted-1redacted-2")
    assert message.content == "Half done."
    assert (message.provider_data or {})["claude_blocks"] == blocks


@pytest.mark.asyncio
async def test_a_thinking_block_without_text_stores_empty_reasoning(tmp_path: Path) -> None:
    """A signed thinking block whose text is empty stores empty reasoning, which tells it from a reply without one."""
    blocks = [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "Done."}]
    provider = route_provider(
        "anthropic",
        tmp_path,
        Wire(sse_reply(blocks)),
        extra_kwargs={"thinking": {"type": "adaptive"}},
    )

    message = (await claude_turn(provider, ModelRequest(messages=_user()))).message

    assert (message.content, message.reasoning_content) == ("Done.", "")


@pytest.mark.asyncio
async def test_a_drained_reply_keeps_what_a_streamed_reply_keeps(tmp_path: Path) -> None:
    """A caller that reads only the finished turn gets every thinking block and the time to its first output."""
    blocks = [
        {"type": "thinking", "thinking": "First. ", "signature": "sig-1"},
        {"type": "thinking", "thinking": "Second.", "signature": "sig-2"},
        {"type": "text", "text": "Done."},
    ]
    provider = route_provider(
        "anthropic",
        tmp_path,
        Wire(sse_reply(blocks)),
        extra_kwargs={"thinking": {"type": "adaptive"}},
    )

    with isolated_provider_environment():
        message = (await complete(provider, ModelRequest(messages=_user()))).message

    assert (message.content, message.reasoning_content) == ("Done.", "First. Second.")
    assert message.metrics.time_to_first_token is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("cumulative", [False, True], ids=["output_only", "cumulative"])
async def test_a_completed_stream_counts_its_usage_once(tmp_path: Path, *, cumulative: bool) -> None:
    """Input usage reported at the start is not counted again when the final delta repeats it."""
    start_usage = {"input_tokens": 1200, "cache_read_input_tokens": 48000, "cache_creation_input_tokens": 800}
    delta_usage = {**start_usage, "output_tokens": 50} if cumulative else {"output_tokens": 50}
    events = [
        {"type": "message_start", "message": claude_message([], usage={**start_usage, "output_tokens": 1})},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Ready"}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": delta_usage},
        {"type": "message_stop"},
    ]
    wire = Wire(sse_response(events, named=True))

    completed = await claude_turn(route_provider("anthropic", tmp_path, wire), ModelRequest(messages=_user()))

    metrics = completed.message.metrics
    assert (
        metrics.tokens.input_tokens,
        metrics.tokens.output_tokens,
        metrics.tokens.cache_read_tokens,
        metrics.tokens.cache_write_tokens,
    ) == (
        1200,
        50,
        48000,
        800,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_first", [True, False], ids=["before-output", "between-output"])
async def test_a_server_tool_invalidates_decode_timing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    tool_first: bool,
) -> None:
    """A hosted tool's output can count toward usage without appearing in the timed text."""
    patch_turn_clock(monkeypatch, 0, 0.25 if tool_first else 9, 10)
    tool = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "weather"}}
    text = {"type": "text", "text": "Let me check. "}
    blocks = [tool, text] if tool_first else [text, tool]
    wire = Wire(sse_reply([*blocks, {"type": "text", "text": "Sunny."}]))

    turn = await claude_turn(route_provider("anthropic", tmp_path, wire), ModelRequest(messages=_user()))

    metrics = turn.message.metrics
    assert metrics.tokens.output_tokens == CLAUDE_USAGE["output_tokens"]
    assert (metrics.decode_duration, metrics.decode_output_tokens) == (None, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thinking",
    [
        None,
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "thinking", "thinking": "A summary.", "signature": "sig"},
    ],
    ids=["none", "omitted", "redacted", "summary"],
)
async def test_anthropic_only_times_a_turn_without_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    thinking: dict[str, str] | None,
) -> None:
    """Even an empty or redacted thinking block means billed output is not attributable to the stream."""
    text = [{"type": "text", "text": part} for part in ("I am ", "ready.")]
    blocks = text if thinking is None else [thinking, *text]
    events = claude_stream_events(claude_message(blocks))
    events = [event for event in events if event.get("delta") != {"type": "thinking_delta", "thinking": ""}]
    patch_turn_clock(monkeypatch, *([0.0] if thinking and thinking.get("thinking") else []), 1, 1.25, 2)
    provider = route_provider("anthropic", tmp_path, Wire(sse_response(events, named=True)))

    turn = await claude_turn(provider, ModelRequest(messages=_user()))

    metrics = turn.message.metrics
    assert metrics.tokens.output_tokens == 9
    assert (metrics.decode_duration, metrics.decode_output_tokens) == ((0.25, 9) if thinking is None else (None, 0))


@pytest.mark.asyncio
async def test_usage_keeps_the_token_counts_and_context_but_not_the_service_tier_or_server_tool_requests(
    tmp_path: Path,
) -> None:
    """The direct API reports its service tier, and a web search its request count, which nothing reads."""
    usage = {**CLAUDE_USAGE, "service_tier": "standard", "server_tool_use": {"web_search_requests": 2}}
    wire = Wire(sse_reply([{"type": "text", "text": "Sunny."}], usage=usage))
    completed = await claude_turn(
        route_provider("anthropic", tmp_path, wire),
        ModelRequest(messages=_user()),
    )
    tokens = TokenCounts(input_tokens=40, output_tokens=9, total_tokens=49, cache_read_tokens=5, cache_write_tokens=3)
    assert replace(completed.message.metrics, duration=None, time_to_first_token=None) == MessageMetrics(
        tokens=tokens,
        context=TokenCounts(input_tokens=40, cache_read_tokens=5, cache_write_tokens=3),
    )


@pytest.mark.asyncio
async def test_cut_off_response_keeps_its_tool_calls_and_stops_at_the_output_limit(tmp_path: Path) -> None:
    """A call the output limit cut off is kept with the arguments that parsed, so the loop can answer it."""
    partial_json = '{"name": "notes.md", "content": "# Not'
    truncated = {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "save_file",
        "input": {},
        "partial_json": partial_json,
    }
    wire = Wire(sse_reply([truncated], stop_reason="max_tokens"))
    events = await claude_events(route_provider("anthropic", tmp_path, wire), ModelRequest(messages=_user()))
    assert [event for event in events if isinstance(event, StreamProgress) and event.tool_args] == [
        StreamProgress(produced_work=True, tool_args=partial_json, tool_call_key=0),
    ]
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.stop_reason, completed.raw_stop_reason) == ("output_limit", "max_tokens")
    assert completed.message.tool_calls == [
        {"id": "toolu_1", "type": "function", "function": {"name": "save_file", "arguments": '{"name": "notes.md"}'}},
    ]


@pytest.mark.asyncio
async def test_block_types_the_sdk_does_not_know_are_kept_for_replay(tmp_path: Path) -> None:
    """A newer block type, which the SDK builds as a text block with its own ``type``, is kept, not read as text."""
    unknown = {"type": "future_block", "payload": "p"}
    text = {"type": "text", "text": "Hi."}
    reply = sse_reply([{**unknown, "deltas": [{"type": "future_delta", "payload": "q"}]}, dict(text)])
    events = await claude_events(route_provider("anthropic", tmp_path, Wire(reply)), ModelRequest(messages=_user()))
    outputs = [event for event in events if isinstance(event, (TextDelta, ReasoningDelta, ToolCallReady))]
    assert outputs == [TextDelta("Hi.")]
    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert completed.message.content == "Hi."
    assert (completed.message.provider_data or {})["claude_blocks"] == [unknown, text]


@pytest.mark.asyncio
async def test_refusal_completes_with_the_refusal_stop_reason(tmp_path: Path) -> None:
    """A safeguard refusal is a completed turn the loop recognizes by its stop reason, not an adapter error."""
    wire = Wire(sse_reply([], stop_reason="refusal"))
    provider = route_provider("anthropic", tmp_path, wire)
    completed = await claude_turn(provider, ModelRequest(messages=_user()))
    assert (completed.stop_reason, completed.raw_stop_reason) == ("refusal", "refusal")
    assert completed.message.content is None
    # Every Claude turn stores its blocks, so a reply without any still reads as one with nothing to replay.
    assert (completed.message.provider_data or {})["claude_blocks"] == []
    assert completed.message.metrics.tokens.input_tokens == 40


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "expected", "retryable"),
    [
        (429, {"type": "rate_limit_error", "message": "Rate limited"}, RateLimited, True),
        (529, {"type": "overloaded_error", "message": "Overloaded"}, ProviderUnavailable, True),
        (503, {"type": "api_error", "message": "Unavailable"}, ProviderUnavailable, True),
        (
            400,
            {"type": "invalid_request_error", "message": "prompt is too long: 300000 tokens"},
            ContextWindowExceeded,
            False,
        ),
        (400, {"type": "invalid_request_error", "message": "messages.0: bad"}, InvalidRequest, False),
        (401, {"type": "authentication_error", "message": "invalid x-api-key"}, ProviderError, False),
    ],
)
async def test_sdk_status_errors_map_to_the_shared_provider_errors(
    tmp_path: Path,
    status: int,
    body: dict[str, Any],
    expected: type[Exception],
    retryable: bool,
) -> None:
    """Each SDK failure becomes the shared error class whose retryable flag the loop decides from."""
    wire = Wire(httpx.Response(status, json={"type": "error", "error": body}, headers={"retry-after": "3"}))
    provider = route_provider("anthropic", tmp_path, wire)
    with pytest.raises(expected) as raised:
        await claude_turn(provider, ModelRequest(messages=_user()))
    assert raised.value.retryable is retryable
    assert raised.value.status_code == status
    assert raised.value.provider == "Anthropic"
    assert raised.value.retry_after_seconds == 3.0
    assert body["message"] in str(raised.value)
    assert len(wire.requests) == 1, "the SDK client never retries; the pipeline alone does"


def _stream_failing_with(error_type: str) -> httpx.Response:
    """A stream that starts the message, then sends an ``error`` event of ``error_type``."""
    start = claude_message([], usage={**CLAUDE_USAGE, "output_tokens": 1}) | {"stop_reason": None}
    error = {"type": "error", "error": {"type": error_type, "message": "Internal server error"}}
    return sse_response([{"type": "message_start", "message": start}, error], named=True)


@pytest.mark.asyncio
async def test_a_mid_stream_api_error_before_output_reissues_the_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ``api_error`` event after the 200 status, before any output, is retried like the same HTTP failure."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    wire = Wire(_stream_failing_with("api_error"), sse_reply([{"type": "text", "text": "hello world"}]))
    provider = pipeline_provider(route_provider("anthropic", tmp_path, wire))

    with isolated_provider_environment():
        turn = await complete(provider, ModelRequest(messages=_user()))

    assert (turn.content, len(wire.requests)) == ("hello world", 2)


@pytest.mark.asyncio
async def test_overload_after_output_keeps_provisional_spend_incomplete(tmp_path: Path) -> None:
    """Message-start usage does not cover text emitted before an explicit overload error."""
    start = claude_message([], usage={"input_tokens": 40, "output_tokens": 1}) | {"stop_reason": None}
    reply = sse_response(
        [
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hello"}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        ],
        named=True,
    )
    wire = Wire(reply)
    provider = pipeline_provider(route_provider("anthropic", tmp_path, wire))
    attempts: list[ProviderCall] = []
    request = ModelRequest(messages=_user(), provider_call_sink=ProviderCallSink(record=attempts.append))
    with isolated_provider_environment(), pytest.raises(ProviderUnavailable) as raised:
        await complete(provider, request)

    assert raised.value.explicit_rejection
    assert len(wire.requests) == 1
    [attempt] = attempts
    assert attempt.outcome == "failed"
    assert attempt.tokens is not None
    assert (attempt.tokens.input_tokens, attempt.tokens.output_tokens) == (40, 1)
    assert attempt.cost_unknown
    model = ModelConfig(provider="anthropic", id=provider.identity.id, pricing=ModelPricing(input=1, output=2))
    cost, unknown, (priced,) = price_run_usage(
        None,
        attempts,
        model_provider=provider.identity.provider,
        model_id=model.id,
        prices=model_prices(Config(models={"default": model})),
    )
    assert cost == priced.cost_usd == pytest.approx(0.000042)
    assert unknown is priced.cost_unknown is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "expected"),
    [
        ("overloaded_error", ProviderUnavailable),
        ("api_error", ProviderUnavailable),
        ("timeout_error", ProviderUnavailable),
        ("rate_limit_error", RateLimited),
        ("invalid_request_error", ProviderError),
    ],
)
async def test_a_mid_stream_error_event_is_classified_by_its_error_type(
    tmp_path: Path,
    error_type: str,
    expected: type[ProviderError],
) -> None:
    """The SDK reports a stream's error event with the 200 status, so the event's error type decides the error."""
    wire = Wire(_stream_failing_with(error_type))
    provider = route_provider("anthropic", tmp_path, wire)

    with pytest.raises(ProviderError) as raised:
        await claude_turn(provider, ModelRequest(messages=_user()))

    assert type(raised.value) is expected
    assert (raised.value.status_code, raised.value.retryable) == (None, expected is not ProviderError)


@pytest.mark.asyncio
async def test_a_direct_route_without_any_credential_fails_as_a_missing_key(tmp_path: Path) -> None:
    """With no key or token anywhere the SDK looks, the request fails unsent and the reply says how to connect one."""
    wire = Wire(sse_reply([{"type": "text", "text": "unreachable"}]))

    with isolated_provider_environment():
        provider = provider_for({"provider": "anthropic", "id": "claude-sonnet-5-6"}, tmp_path, wire.client)
        with pytest.raises(AuthenticationFailed) as raised:
            await claude_turn(provider, ModelRequest(messages=_user()))

    assert (raised.value.code, raised.value.provider, wire.requests) == (MISSING_API_KEY, "Anthropic", [])
    assert "Connect your AI provider" in describe_reply_error(raised.value).plain_text


@pytest.mark.asyncio
async def test_transport_failures_are_retryable_provider_unavailable(tmp_path: Path) -> None:
    """A connection that never reaches the provider is retryable."""

    def fail(request: httpx2.Request) -> httpx.Response:
        msg = "connection refused"
        raise httpx2.ConnectError(msg, request=request)

    provider = route_provider("anthropic", tmp_path, Wire(fail))
    with pytest.raises(ProviderUnavailable) as raised:
        await claude_turn(provider, ModelRequest(messages=_user()))
    assert raised.value.retryable is True
    assert raised.value.status_code is None


@pytest.mark.asyncio
async def test_summary_overrides_drop_thinking_cache_markers_and_sampling(tmp_path: Path) -> None:
    """One-off summary requests send no thinking setting, no cache writes, and no sampling, with their own limits."""
    wire = Wire(sse_reply([{"type": "text", "text": "Summary."}]))
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="claude-sonnet-4-5",
        extra_kwargs={
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "temperature": 0.7,
            "max_tokens": 512,
            "request_params": {"extra_body": {"thinking": {"type": "enabled", "budget_tokens": 2048}, "top_k": 4}},
        },
    )
    overrides = RequestOverrides(temperature=0.1, prompt_cache=False, prompt_cache_ttl="5m", omit_thinking_setting=True)
    messages = [*_user("Summarize."), Message(role="assistant", content="Earlier answer.")]
    await claude_turn(provider, ModelRequest(messages=messages, overrides=overrides))
    body = wire.body()
    assert "thinking" not in body
    assert body["max_tokens"] == 512
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    assert "cache_control" not in json.dumps(body)
    # Sonnet 4.5 accepts prefill, and thinking is off, so the history may end with the assistant turn.
    assert body["messages"][-1]["role"] == "assistant"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id"),
    [
        ("anthropic", "claude-sonnet-5-6"),
        ("anthropic", "claude-haiku-5-5"),
        ("bedrock_claude", "anthropic.claude-haiku-5-5"),
        ("vertexai_claude", "claude-haiku-5-5"),
    ],
)
async def test_default_sampling_models_lose_sampling_controls_everywhere(
    tmp_path: Path,
    route: str,
    model_id: str,
) -> None:
    """The newest Claude generations reject non-default sampling, so authored and overriding values are dropped."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(
        route,
        tmp_path,
        wire,
        id=model_id,
        extra_kwargs={"temperature": 0.7, "top_p": 0.9, "request_params": {"extra_body": {"top_k": 3}}},
    )
    await claude_turn(provider, ModelRequest(messages=_user(), overrides=RequestOverrides(temperature=0.2)))
    body = wire.body()
    assert not {"temperature", "top_p", "top_k"} & body.keys()
    # The request ends with the conversation's own user turn and adds none: these models reject prefill.
    assert body["messages"][-1]["content"][0]["text"] == "Hello"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id", "version", "sampling"),
    [
        ("anthropic", "claude-sonnet-4-5", "2026-10-21", {}),
        ("vertexai_claude", "claude-sonnet-4-5", "2026-10-21", {}),
        ("bedrock_claude", "anthropic.claude-haiku-5-5", "2026-10-21", {}),
        ("bedrock_claude", "anthropic.claude-mythos-preview-v1:0", "2026-10-21", {}),
        ("bedrock_claude", _OPAQUE_BEDROCK_ARN, "2026-10-21", {}),
        # Bedrock serves 2026-10-21 for Claude 4.7 and later only, so an older model keeps 2023-06-01 and sampling.
        ("bedrock_claude", "anthropic.claude-haiku-4-5", "2023-06-01", {"temperature": 0.2, "top_k": 3, "top_p": 0.9}),
    ],
)
async def test_only_an_older_claude_on_bedrock_keeps_the_old_api_version_and_sampling(
    tmp_path: Path,
    route: str,
    model_id: str,
    version: str,
    sampling: dict[str, float],
) -> None:
    """API version 2026-10-21 rejects sampling on every model; Bedrock keeps a model older than 4.7 on 2023-06-01."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(
        route,
        tmp_path,
        wire,
        id=model_id,
        extra_kwargs={"temperature": 0.7, "top_k": 3, "request_params": {"top_p": 0.9}},
    )
    assert provider.capabilities.provider_default_sampling == (not sampling)
    await claude_turn(provider, ModelRequest(messages=_user(), overrides=RequestOverrides(temperature=0.2)))
    body = wire.body()
    assert {name: body[name] for name in ("temperature", "top_p", "top_k") if name in body} == sampling
    sent = (
        body.get("anthropic_version") if route == "vertexai_claude" else wire.requests[0].headers["anthropic-version"]
    )
    assert sent == version


@pytest.mark.asyncio
@pytest.mark.parametrize("route", sorted(ROUTE_CONFIGS))
async def test_env_custom_headers_reach_only_the_direct_api(tmp_path: Path, route: str) -> None:
    """Only the direct API sends and fingerprints environment headers and their beta flags."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(route, tmp_path, wire, extra_kwargs={"default_headers": {"X-Shared": "configured"}})
    direct = route == "anthropic"
    beta = "files-api-2025-04-14"
    with isolated_provider_environment(), pytest.MonkeyPatch.context() as monkeypatch:
        baseline = provider.cache_route_key
        headers = "X-Env-Marker: from-env\nx-shared: from-env"
        monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", headers)
        with_marker = provider.cache_route_key
        assert (with_marker != baseline) is direct
        monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", f"{headers}\nAnthropic-Beta: {beta}")
        assert (provider.cache_route_key != with_marker) is direct
        assert [event async for event in provider.stream(ModelRequest(messages=_user()))]
    sent = wire.requests[0].headers
    assert sent.get("x-env-marker") == ("from-env" if direct else None)
    assert sent.get_list("x-shared") == ["configured"]
    assert (beta in sent.get("anthropic-beta", "").split(",")) is direct
    if direct:
        assert sent.get_list("anthropic-beta") == [f"{beta},{_THINKING_BINDING_BETA}"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_params",
    [{"model": "anthropic.claude-haiku-4-5"}, {"extra_body": {"model": "anthropic.claude-haiku-4-5"}}],
    ids=["model", "extra-body-model"],
)
async def test_the_bedrock_api_version_follows_the_model_the_body_names(
    tmp_path: Path,
    request_params: dict[str, Any],
) -> None:
    """A raw ``model`` override decides the Bedrock API version and sampling, not the configured id."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    authored = {"temperature": 0.7, "request_params": request_params}
    provider = route_provider("bedrock_claude", tmp_path, wire, id="anthropic.claude-haiku-5-5", extra_kwargs=authored)
    await claude_turn(provider, ModelRequest(messages=_user()))
    body = wire.body()
    assert (body["model"], body.get("temperature")) == ("anthropic.claude-haiku-4-5", 0.7)
    assert wire.requests[0].headers["anthropic-version"] == "2023-06-01"


@pytest.mark.asyncio
async def test_dropped_sampling_controls_are_logged_once_per_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config whose sampling controls go unsent hears so once, naming them; a model that sends them hears nothing."""
    monkeypatch.setattr(claude_messages, "_SAMPLING_WARNED", set())
    authored = {"temperature": 0.7, "request_params": {"extra_body": {"top_k": 3}}}
    with capture_logs() as logs:
        for _ in range(2):
            route_provider("anthropic", tmp_path, Wire(), extra_kwargs=authored)
            route_provider("bedrock_claude", tmp_path, Wire(), id="anthropic.claude-haiku-4-5", extra_kwargs=authored)
    warnings = [log for log in logs if log["event"] == "claude_sampling_controls_dropped"]
    assert [(log["route"], log["names"]) for log in warnings] == [("anthropic", ["temperature", "top_k"])]


def test_unrecognized_claude_capabilities_warn_once_for_the_sent_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ambiguous Claude IDs warn, with the effective ID even when the config overrides it."""
    monkeypatch.setattr(claude_messages, "_UNKNOWN_CLAUDE_WARNED", set())
    with capture_logs() as logs:
        for _ in range(2):
            route_provider("bedrock_claude", tmp_path, Wire(), id=_OPAQUE_BEDROCK_ARN)
            route_provider(
                "anthropic",
                tmp_path,
                Wire(),
                extra_kwargs={"request_params": {"model": "claude-sonnet-latest"}},
            )
            route_provider("anthropic", tmp_path, Wire(), id="minimax-m3")
            route_provider("anthropic", tmp_path, Wire(), id="claude-fable-5-9")
    warnings = [log for log in logs if log["event"] == "claude_model_capabilities_unrecognized"]
    assert [(log["route"], log["model"], log["log_level"]) for log in warnings] == [
        ("bedrock_claude", _OPAQUE_BEDROCK_ARN, "warning"),
        ("anthropic", "claude-sonnet-latest", "warning"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id"),
    [("anthropic", "claude-sonnet-5-6"), ("bedrock_claude", _OPAQUE_BEDROCK_ARN)],
)
async def test_history_ending_with_an_assistant_turn_gets_a_trailing_user_turn(
    tmp_path: Path,
    route: str,
    model_id: str,
) -> None:
    """Models without prefill, and any model with thinking on, need the request to end with a user turn."""
    wire = Wire(sse_reply([{"type": "text", "text": "More."}]))
    provider = route_provider(route, tmp_path, wire, id=model_id)
    stored = {
        "claude_blocks": [{"type": "thinking", "thinking": "t", "signature": "s"}, {"type": "text", "text": "A"}],
    }
    messages = [
        *_user(),
        Message(role="assistant", content="A", reasoning_content="t", provider_data=stored),
        Message(role="assistant", content="B"),
    ]
    await claude_turn(provider, ModelRequest(messages=messages))
    turns = wire.body()["messages"]
    assert turns[-1]["role"] == "user"
    assert [(block["type"], block["text"]) for block in turns[-1]["content"]] == [("text", "continue")]
    # Two assistant turns share one message only without the earlier turn's thinking.
    assert [(block["type"], block["text"]) for block in turns[-2]["content"]] == [("text", "A"), ("text", "B")]


@pytest.mark.asyncio
async def test_an_assistant_turn_with_nothing_to_replay_is_left_out(tmp_path: Path) -> None:
    """A stream cut off before any output stores an empty assistant turn; the user turns around it merge instead."""
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    provider = route_provider("anthropic", tmp_path, wire)
    cut_off = Message(
        role="assistant",
        meta=MessageMeta(model=ModelProvenance("claude-sonnet-5-6", "Anthropic")),
    )
    messages = [*_user("Summarize the report."), cut_off, Message(role="user", content="Try again.")]
    await claude_turn(provider, ModelRequest(messages=messages))
    turns = wire.body()["messages"]
    assert [turn["role"] for turn in turns] == ["user"]
    assert [block["text"] for block in turns[0]["content"]] == ["Summarize the report.", "Try again."]


@pytest.mark.parametrize(
    ("model_id", "prefill"),
    [
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0", True),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        (_OPAQUE_BEDROCK_ARN, False),
        ("global.anthropic.claude-opus-4-6-v1:0", False),
        ("claude-sonnet-4@20250514", True),
        ("anthropic/claude-opus-4.5", True),
        ("anthropic/claude-opus-4-6", False),
        ("claude-sonnet-4-6", False),
    ],
)
def test_prefill_support_reads_the_model_behind_route_decorated_ids(model_id: str, *, prefill: bool) -> None:
    """Bedrock's region prefix and version suffix, Vertex's snapshot, and a gateway's provider path hide no model."""
    assert supports_prefill(model_id) is prefill


def test_opaque_bedrock_govcloud_profile_disables_prefill_and_forced_tools() -> None:
    """An application profile does not identify a Claude release even if its name looks like one."""
    model_id = "arn:aws-us-gov:bedrock:us-gov-west-1:123456789012:application-inference-profile/claude-haiku-4-5"

    assert not supports_prefill(model_id)
    assert not supports_forced_tool_use(model_id, manual_thinking=False)


@pytest.mark.parametrize(
    ("model_id", "structured"),
    [
        ("anthropic/claude-3-5-haiku-20241022", False),
        ("us.anthropic.claude-3-7-sonnet-20250219-v1:0", False),
        ("claude-sonnet-4@20250514", False),
        ("anthropic/claude-opus-4-6", True),
        ("claude-sonnet-5-6", True),
    ],
)
def test_structured_output_support_reads_the_model_behind_route_decorated_ids(
    model_id: str,
    *,
    structured: bool,
) -> None:
    """A gateway path, Bedrock region, or Vertex snapshot does not make an older Claude model count as supporting it."""
    assert supports_structured_outputs(model_id) is structured


@pytest.mark.asyncio
async def test_audio_inputs_are_not_sent(tmp_path: Path) -> None:
    """Claude takes images and documents; audio stays out of the request for the media fallback to describe."""
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    provider = route_provider("anthropic", tmp_path, wire)
    audio = Audio(content=b"RIFF....WAVE", mime_type="audio/wav")
    await claude_turn(provider, ModelRequest(messages=[Message(role="user", content="Listen.", audio=[audio])]))
    assert [block["type"] for block in wire.body()["messages"][0]["content"]] == ["text"]


class _Answer(BaseModel):
    city: str


@pytest.mark.asyncio
async def test_direct_route_sends_strict_tools_and_schemas_under_the_structured_outputs_beta(tmp_path: Path) -> None:
    """Strict tools and a pydantic response format use the SDK's beta method with its header."""
    wire = Wire(sse_reply([{"type": "text", "text": '{"city": "Paris"}'}]))
    provider = route_provider("anthropic", tmp_path, wire)
    tools = [
        ToolSpec(
            name="pick",
            description="Pick.",
            parameters={"type": "object", "properties": {}},
            strict=True,
        ),
    ]
    completed = await claude_turn(
        provider,
        ModelRequest(messages=_user(), tools=tools, output_schema=_Answer),
    )
    request = wire.requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["anthropic-beta"] == f"structured-outputs-2025-11-13,{_THINKING_BINDING_BETA}"
    body = wire.body()
    assert body["stream"] is True
    assert body["tools"][0]["strict"] is True
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert completed.message.content == '{"city": "Paris"}'
    assert (completed.stop_reason, completed.raw_stop_reason) == ("end", None)


@pytest.mark.asyncio
async def test_authored_output_config_and_stop_sequences_reach_the_request(tmp_path: Path) -> None:
    """``output_config`` and ``stop_sequences`` go out as authored; a structured answer adds its format beside them."""
    wire = Wire(sse_reply([{"type": "text", "text": '{"city": "Paris"}'}]))
    authored = {"output_config": {"effort": "low"}, "stop_sequences": ["</answer>"]}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=authored)
    await claude_turn(provider, ModelRequest(messages=_user(), output_schema=_Answer))
    body = wire.body()
    assert body["stop_sequences"] == ["</answer>"]
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert provider.settings.output_config == {"effort": "low"}, "the format never leaks into the authored setting"


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["settings", "request_params", "extra_body", "extra_body_format_only"])
async def test_anthropic_plain_text_strips_only_the_effective_output_format(tmp_path: Path, source: str) -> None:
    """Plain text removes JSON shaping but keeps the effective effort and other authored fields."""
    fmt = {"type": "json_schema", "schema": {"type": "object"}}
    output = {"format": fmt, "effort": "low"} if source != "extra_body_format_only" else {"format": fmt}
    if source == "settings":
        kwargs = {"output_config": output}
    elif source == "request_params":
        kwargs = {"output_config": {"effort": "high"}, "request_params": {"output_config": output}}
    else:
        kwargs = {
            "output_config": {"effort": "high"},
            "request_params": {"extra_body": {"output_config": output, "stop_sequences": ["</answer>"]}},
        }
    wire = Wire(sse_reply([{"type": "text", "text": "A draft."}]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=kwargs)
    request = ModelRequest(messages=_user())
    await claude_turn(provider, replace(request, overrides=RequestOverrides(plain_text=True)))
    plain = wire.body()
    await claude_turn(provider, request)
    regular = wire.body()
    assert regular["output_config"] == output
    if source == "extra_body_format_only":
        assert "output_config" not in plain
    else:
        assert plain["output_config"] == {"effort": "low"}
    assert plain.get("stop_sequences") == regular.get("stop_sequences")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id", "extra_kwargs", "max_tokens"),
    [
        ("anthropic", "claude-opus-5-6", {}, 128_000),
        ("anthropic", "claude-sonnet-4-6", {}, 128_000),
        ("anthropic", "claude-haiku-4-5-20251001", {}, 64_000),
        ("anthropic", "claude-3-7-sonnet-20250219", {}, 8192),
        ("vertexai_claude", "claude-opus-5-6", {}, 8192),
        ("bedrock_claude", "anthropic.claude-opus-5-5", {}, 8192),
        ("anthropic", "claude-opus-5-6", {"max_tokens": 2000}, 2000),
        ("anthropic", "claude-opus-5-6", {"request_params": {"max_tokens": 3000}}, 3000),
        ("bedrock_claude", "anthropic.claude-opus-5-5", {"max_tokens": 32_000}, 32_000),
    ],
    ids=[
        "direct-claude-5",
        "direct-sonnet-4-6",
        "direct-haiku-4-5",
        "direct-unlisted-model",
        "vertex",
        "bedrock",
        "authored",
        "authored-request-params",
        "authored-bedrock",
    ],
)
async def test_a_reply_may_reach_the_models_maximum_output_only_on_the_direct_api(
    tmp_path: Path,
    route: str,
    model_id: str,
    extra_kwargs: dict[str, Any],
    max_tokens: int,
) -> None:
    """Vertex and Bedrock count the requested output against their quotas up front, so they keep the 8,192 cap.

    An authored ``max_tokens`` wins on every route, and a model the direct route does not list keeps 8,192.
    """
    wire = Wire(sse_reply([{"type": "text", "text": "ok"}]))
    provider = route_provider(route, tmp_path, wire, id=model_id, extra_kwargs=extra_kwargs)
    await claude_turn(provider, ModelRequest(messages=_user()))
    assert wire.body()["max_tokens"] == max_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [False, True], ids=["plain", "structured-output"])
async def test_documents_ask_for_no_citations(tmp_path: Path, *, structured: bool) -> None:
    """No MindRoom reply shows citations, so a document never asks for them, with or without structured output."""
    wire = Wire(sse_reply([{"type": "text", "text": '{"city": "Paris"}'}]))
    provider = route_provider("anthropic", tmp_path, wire)
    document = File(content=b"Paris is in France.", mime_type="text/plain")
    messages = [Message(role="user", content="Where is Paris?", files=[document])]
    request = ModelRequest(messages=messages, output_schema=_Answer if structured else None)

    await claude_turn(provider, request)

    body = wire.body()
    (block,) = [block for block in body["messages"][-1]["content"] if block["type"] == "document"]
    assert ("citations" in block, "output_config" in body) == (False, structured)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id"),
    [
        ("bedrock_claude", "anthropic.claude-haiku-4-5"),
        ("bedrock_claude", "anthropic.claude-haiku-5-5"),
        ("vertexai_claude", "claude-opus-4-6"),
        ("vertexai_claude", "publisher/opaque-model"),
        ("anthropic", "claude-3-5-haiku-latest"),
    ],
)
async def test_a_route_without_native_structured_output_forces_the_answer_tool(
    tmp_path: Path,
    route: str,
    model_id: str,
) -> None:
    """Where the model accepts forced tool use, the output schema goes as the one tool the request forces."""
    call = {"type": "tool_use", "id": "toolu_1", "name": "structured_output", "input": {"city": "Paris"}}
    wire = Wire(sse_reply([call], stop_reason="tool_use"))
    provider = route_provider(route, tmp_path, wire, id=model_id)

    completed = await claude_turn(provider, ModelRequest(messages=_user(), output_schema=_Answer))

    body = wire.body()
    assert provider.capabilities.structured_output == "forced_tool"
    assert body["tool_choice"] == {"type": "tool", "name": "structured_output"}
    assert [(tool["name"], tool["input_schema"]) for tool in body["tools"]] == [
        ("structured_output", _Answer.model_json_schema()),
    ]
    assert "output_config" not in body
    assert [json.loads(call["function"]["arguments"]) for call in completed.message.tool_calls] == [{"city": "Paris"}]


@pytest.mark.parametrize(
    ("route", "model_id", "extra_kwargs"),
    [
        ("bedrock_claude", "anthropic.claude-sonnet-5-5", {}),
        ("bedrock_claude", "anthropic.claude-opus-5-5", {}),
        ("vertexai_claude", "claude-fable-5-2", {}),
        ("vertexai_claude", "claude-fable-latest", {}),
        ("vertexai_claude", "claude-mythos-5-2", {}),
        ("bedrock_claude", "anthropic.claude-fable-5-9-v1:0", {}),
        ("bedrock_claude", "anthropic.claude-haiku-6-0", {}),
        ("bedrock_claude", _OPAQUE_BEDROCK_ARN, {}),
        ("bedrock_claude", "anthropic.claude-haiku-4-5", {"thinking": {"type": "enabled", "budget_tokens": 2048}}),
    ],
)
def test_a_model_that_rejects_forced_tool_use_answers_in_json_mode(
    tmp_path: Path,
    route: str,
    model_id: str,
    extra_kwargs: dict[str, Any],
) -> None:
    """Avoid forced tools on rejecting or unrecognized Claude models and with manual extended thinking."""
    provider = route_provider(route, tmp_path, Wire(sse_reply([])), id=model_id, extra_kwargs=extra_kwargs)

    assert provider.capabilities.structured_output == "json_mode"


@pytest.mark.asyncio
async def test_vertex_route_strips_strict_and_answers_in_json_mode(tmp_path: Path) -> None:
    """Vertex rejects provider-level strict fields and has no structured output, so the schema stays out."""
    wire = Wire(sse_reply([{"type": "text", "text": "{}"}]))
    provider = route_provider("vertexai_claude", tmp_path, wire)
    tools = [
        ToolSpec(
            name="pick",
            description="Pick.",
            parameters={"type": "object", "properties": {}},
            strict=True,
        ),
    ]
    await claude_turn(provider, ModelRequest(messages=_user(), tools=tools, output_schema=_Answer))
    request = wire.requests[0]
    assert request.url.path.endswith(":streamRawPredict")
    assert request.headers["anthropic-beta"] == _THINKING_BINDING_BETA
    body = wire.body()
    assert "strict" not in body["tools"][0]
    assert "output_config" not in body


@pytest.mark.asyncio
async def test_gateway_claude_binds_thinking_without_prefill_or_a_forced_tool(tmp_path: Path) -> None:
    """A gateway namespace does not hide the release that enforces the thinking prefix."""
    model_id = "vertex_ai/claude-fable-5-2"
    wire = Wire(sse_reply([{"type": "text", "text": '{"city":"Paris"}'}]))
    provider = route_provider("vertexai_claude", tmp_path, wire, id=model_id)
    request = ModelRequest(
        messages=[*_user(), Message(role="assistant", content="First answer.")],
        output_schema=_Answer,
    )
    await claude_turn(provider, request)

    assert checks_thinking_prefix(model_id, "anthropic")  # Not the Vertex route's fallback for unknown models.
    assert not supports_prefill(model_id)
    assert provider.capabilities.structured_output == "json_mode"
    body = wire.body()
    assert wire.requests[0].headers["anthropic-beta"] == _THINKING_BINDING_BETA
    assert body["thinking"] == {"type": "adaptive", "block_binding": _DROP_STALE}
    assert body["messages"][-1]["role"] == "user"
    assert "tool_choice" not in body


@pytest.mark.asyncio
async def test_a_beta_authored_in_request_params_stays_beside_the_thinking_binding_beta(tmp_path: Path) -> None:
    """A beta an operator writes into ``request_params`` is still sent when MindRoom adds the binding beta."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={"request_params": {"betas": ["authored-beta-2026-01-01"]}},
    )
    await claude_turn(provider, ModelRequest(messages=_user()))
    assert wire.requests[0].headers["anthropic-beta"] == f"authored-beta-2026-01-01,{_THINKING_BINDING_BETA}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "extra_kwargs"),
    [
        pytest.param(
            "anthropic",
            {"request_params": {"extra_headers": {"Anthropic-Beta": "mcp-a, mcp-b", "x-trace": "1"}}},
            id="request-headers",
        ),
        pytest.param(
            "anthropic",
            {"default_headers": {"anthropic-beta": "mcp-a,mcp-b", "x-trace": "1"}},
            id="defaults",
        ),
        pytest.param(
            "anthropic",
            {"client_params": {"default_headers": {"ANTHROPIC-BETA": "mcp-a,mcp-b", "x-trace": "1"}}},
            id="client-params-defaults",
        ),
        pytest.param(
            "vertexai_claude",
            {"request_params": {"extra_headers": {"anthropic-beta": "mcp-a,mcp-b", "x-trace": "1"}}},
            id="vertex-request-headers",
        ),
        pytest.param(
            "bedrock_claude",
            {"default_headers": {"anthropic-beta": "mcp-a,mcp-b", "x-trace": "1"}},
            id="bedrock-defaults",
        ),
    ],
)
async def test_a_beta_authored_in_a_header_map_joins_the_request_s_betas_in_one_header(
    tmp_path: Path,
    route: str,
    extra_kwargs: dict[str, Any],
) -> None:
    """A request's ``extra_headers`` would replace the betas the SDK sends, and those would replace a default one.

    So an authored ``anthropic-beta`` joins the request's betas, first, and the request sends exactly one header; the
    other authored headers go out unchanged.
    """
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(route, tmp_path, wire, extra_kwargs={"betas": ["mcp-b"], **extra_kwargs})
    await claude_turn(provider, ModelRequest(messages=_user()))
    headers = wire.requests[0].headers
    added = [] if route == "bedrock_claude" else [_THINKING_BINDING_BETA]
    assert [value for name, value in headers.multi_items() if name.lower() == "anthropic-beta"] == [
        ",".join(["mcp-b", "mcp-a", *added]),
    ]
    assert headers["x-trace"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("required", "injected"),
    [
        (False, " mcp-client-2025-04-04, files-api-2025-04-14, mcp-client-2025-04-04 "),
        (True, f"mcp-client-2025-04-04, {_THINKING_BINDING_BETA}, files-api-2025-04-14"),
        (True, ""),
    ],
    ids=["enables-beta-method", "extends-required-betas", "empty-header"],
)
async def test_injected_beta_headers_extend_the_requests_betas(
    tmp_path: Path,
    *,
    required: bool,
    injected: str,
) -> None:
    """Bound betas select the beta method and never replace the betas the request already needs."""
    wire = Wire(sse_reply([{"type": "text", "text": '{"city": "Paris"}'}]))
    fallbacks = [{"model": "claude-opus-5-6"}]
    # The stable SDK method does not take ``fallbacks``.
    extra_kwargs = {"request_params": {"fallbacks": fallbacks, "extra_headers": {"x-trace": "authored"}}}
    if required:
        extra_kwargs["context_management"] = {"edits": [{"type": "compact_20260112"}]}
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="claude-sonnet-5-6" if required else "claude-sonnet-4-6",
        extra_kwargs=extra_kwargs,
    )
    with bind_request_headers(lambda: {"Anthropic-Beta": injected, "x-trace": "injected"}):
        await claude_turn(provider, ModelRequest(messages=_user(), output_schema=_Answer if required else None))
    betas = ["structured-outputs-2025-11-13", "compact-2026-01-12", _THINKING_BINDING_BETA] if required else []
    if injected:
        betas.extend(["mcp-client-2025-04-04", "files-api-2025-04-14"])
    headers = wire.requests[0].headers
    assert [value for name, value in headers.multi_items() if name == "anthropic-beta"] == [",".join(betas)]
    assert headers["x-trace"] == "injected"
    assert wire.body()["fallbacks"] == fallbacks


@pytest.mark.asyncio
async def test_bound_beta_replaces_authored_headers_but_preserves_configured_and_required_betas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replace the winning header layer without dropping the beta a binding needs."""
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Anthropic-Beta: from-env")
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={"betas": ["configured"], "request_params": {"extra_headers": {"anthropic-beta": "from-request"}}},
    )
    headers = {"Anthropic-Beta": "shadowed", "ANTHROPIC-BETA": " callback , , callback "}
    with bind_request_headers(lambda: headers):
        result = await claude_turn(provider, ModelRequest(messages=_user()))
    assert wire.requests[0].headers.get_list("anthropic-beta") == [f"configured,{_THINKING_BINDING_BETA},callback"]
    settings = replace(
        provider.settings,
        default_headers={"anthropic-beta": ""},
        request_params=None,
        betas=("configured", "callback"),
    )
    assert result.message.meta.cache_routing == replace(provider, settings=settings).cache_route_key
    assert result.message.meta.cache_routing != provider.cache_route_key


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", ["system", "version", "query"])
async def test_claude_cache_keys_follow_effective_body_and_routing(tmp_path: Path, changed: str) -> None:
    """Raw body overrides change the context, and effective header/query overrides change the cache route too."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    request = ModelRequest(messages=_user())
    defaults = {
        "default_headers": {"anthropic-version": "2026-10-21"},
        "client_params": {"default_query": {"route": "a"}},
    }
    system = [{"type": "text", "text": "Raw instructions."}]
    overrides = {
        "system": {"extra_body": {"system": system}},
        "version": {"extra_headers": {"Anthropic-Version": "2023-06-01"}},
        "query": {"extra_query": {"route": "b"}},
    }
    base = route_provider("anthropic", tmp_path, wire, extra_kwargs=defaults)
    alternate = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={**defaults, "request_params": overrides[changed]},
    )
    for model in (base, alternate):
        await claude_turn(model, request)
        assert is_v2_stamp(model.cache_route_key)
        assert is_v2_stamp(model.context_key(request))
    if changed == "system":
        assert wire.body(0)["system"] != wire.body(1)["system"] == system
    elif changed == "version":
        assert [sent.headers["anthropic-version"] for sent in wire.requests] == ["2026-10-21", "2023-06-01"]
    else:
        assert [sent.url.params["route"] for sent in wire.requests] == ["a", "b"]
    assert (base.cache_route_key != alternate.cache_route_key) is (changed != "system")
    assert base.context_key(request) != alternate.context_key(request)


@pytest.mark.asyncio
async def test_claude_cache_keys_ignore_decoding_trace_and_credentials(tmp_path: Path) -> None:
    """Reply limits, metadata, and transport credentials do not invalidate a cache prefix."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    request = ModelRequest(messages=_user())
    sent_keys = []
    for index in (10, 20):
        provider = route_provider(
            "anthropic",
            tmp_path,
            wire,
            api_key=f"dummy-key-{index}",
            extra_kwargs={
                "max_tokens": index,
                "stop_sequences": [f"stop-{index}"],
                "default_headers": {"traceparent": f"trace-{index}"},
                "request_params": {
                    "extra_query": {"access_token": f"dummy-query-{index}"},
                    "extra_body": {"metadata": {"user_id": f"user-{index}"}},
                },
            },
        )
        await claude_turn(provider, request)
        sent = wire.requests[-1]
        assert sent.headers["traceparent"] == f"trace-{index}"
        assert sent.headers["x-api-key"] == f"dummy-key-{index}"
        assert sent.url.params["access_token"] == f"dummy-query-{index}"
        assert wire.body()["max_tokens"] == index
        assert wire.body()["stop_sequences"] == [f"stop-{index}"]
        assert wire.body()["metadata"] == {"user_id": f"user-{index}"}
        assert "dummy-" not in repr(provider.model_params)
        sent_keys.append((provider.cache_route_key, provider.context_key(request)))
    assert sent_keys[0] == sent_keys[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["request-params", "extra-body"])
async def test_claude_raw_messages_disable_context_and_prefix_keys(tmp_path: Path, *, nested: bool) -> None:
    """A request cannot prove which conversation it answered when its wire body replaces that conversation."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    raw_text = "Raw input."
    raw = {"messages": [{"role": "user", "content": raw_text}]}
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={"request_params": {"extra_body": raw} if nested else raw},
    )
    system, user = _user()
    attachment = File(content="An attachment from the replaced history.", mime_type="text/plain")
    request = ModelRequest(messages=(system, replace(user, files=[attachment])))
    await claude_turn(provider, request)
    assert wire.body()["messages"] == raw["messages"]
    assert provider.request_tokens(request) == count(provider.token_counter, f"{system.content}{raw_text}")
    assert provider.context_key(request) is None
    assert request_prefixes(provider, request) == [None] * (len(request.messages) + 1)


@pytest.mark.asyncio
async def test_injected_claude_betas_stamp_routing_and_reject_warm_only_dispatch(tmp_path: Path) -> None:
    """Runtime beta changes are stamped, and warm-only attempts reject them before the send hook or HTTP."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider("anthropic", tmp_path, wire)
    request = ModelRequest(messages=_user())
    beta = "files-api-2025-04-14"
    headers = Mock(return_value={"Anthropic-Beta": f"{beta}, {_THINKING_BINDING_BETA}", "x-run": "first"})
    static_context = provider.context_key(request)
    with bind_request_headers(headers):
        assert provider.context_key(request) == static_context
        completed = await claude_turn(provider, request)
    headers.assert_called_once_with()
    assert wire.requests[-1].headers["anthropic-beta"].split(",") == [_THINKING_BINDING_BETA, beta]
    assert wire.requests[-1].headers["x-run"] == "first"
    authored = replace(provider, settings=replace(provider.settings, betas=(beta,)))
    assert completed.message.meta.cache_routing == authored.cache_route_key != provider.cache_route_key

    on_send = AsyncMock()
    warm_only = replace(request, overrides=RequestOverrides(warm_cache_only=True), on_send=on_send)
    headers.reset_mock()
    with bind_request_headers(headers), pytest.raises(WarmCacheUnavailableError, match="routing_key_mismatch"):
        await claude_turn(provider, warm_only)
    headers.assert_called_once_with()
    on_send.assert_not_awaited()
    assert len(wire.requests) == 1

    with bind_request_headers(lambda: {"Anthropic-Beta": _THINKING_BINDING_BETA, "x-run": "second"}):
        unchanged = await claude_turn(provider, warm_only)
    assert wire.requests[-1].headers["x-run"] == "second"
    assert unchanged.message.meta.cache_routing is None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "bedrock_claude"])
@pytest.mark.parametrize("name", ["x-tenant-id", "x-portkey-config", "anthropic-workspace-id"])
async def test_claude_dispatch_tracks_routing_headers_and_implicit_version(
    tmp_path: Path,
    route: str,
    name: str,
) -> None:
    """Configured tenants and known callback-only selectors partition the cache, but traces do not."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider(route, tmp_path, wire, extra_kwargs={"default_headers": {"X-Tenant-ID": "A"}})
    warm = ModelRequest(messages=_user(), overrides=RequestOverrides(warm_cache_only=True))
    await claude_turn(provider, warm)
    version = wire.requests[0].headers["anthropic-version"]
    with bind_request_headers(lambda: {"Anthropic-Version": version, "x-trace": "trace-1"}):
        unchanged = await claude_turn(provider, warm)
    assert unchanged.message.meta.cache_routing is None
    assert wire.requests[-1].headers["x-trace"] == "trace-1"

    with bind_request_headers(lambda: {name: "backend-a"}):
        with pytest.raises(WarmCacheUnavailableError, match="routing_key_mismatch"):
            await claude_turn(provider, warm)
        assert len(wire.requests) == 2
        changed = await claude_turn(provider, replace(warm, overrides=RequestOverrides()))
    assert wire.requests[-1].headers.get_list(name) == ["backend-a"]
    assert is_v2_stamp(changed.message.meta.cache_routing)
    assert changed.message.meta.cache_routing != provider.cache_route_key


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_id", ["ws-B", ""], ids=["other", "empty"])
async def test_claude_workspace_id_overrides_client_headers_for_cache_routing(
    tmp_path: Path,
    workspace_id: str,
) -> None:
    """A bound workspace replaces the typed header, not the already shadowed environment default."""
    with isolated_provider_environment(), pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Anthropic-Workspace-Id: ws-A")
        wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
        provider = route_provider(
            "anthropic",
            tmp_path,
            wire,
            extra_kwargs={
                "request_params": {"workspace_id": workspace_id, "extra_body": {"workspace_id": "body-only"}},
            },
        )
        request = ModelRequest(messages=_user())
        await complete(provider, request)
        assert wire.requests[-1].headers.get_list("anthropic-workspace-id") == [workspace_id]
        assert wire.body()["workspace_id"] == "body-only"

        with bind_request_headers(lambda: {"anthropic-workspace-id": "ws-A"}):
            warm = replace(request, overrides=RequestOverrides(warm_cache_only=True))
            with pytest.raises(WarmCacheUnavailableError, match="routing_key_mismatch"):
                await complete(provider, warm)
            assert len(wire.requests) == 1
            changed = await complete(provider, request)
        assert wire.requests[-1].headers.get_list("anthropic-workspace-id") == ["ws-A"]
        base = route_provider("anthropic", tmp_path, wire)
        assert changed.message.meta.cache_routing == base.cache_route_key != provider.cache_route_key


@pytest.mark.asyncio
async def test_claude_sdk_workspace_preserves_warm_cache(tmp_path: Path) -> None:
    """OAuth turns prove warmth for their configured workspace, but not for another workspace."""
    credentials = tmp_path / "credentials.json"
    credentials.write_text('{"access_token": "test-oauth-token"}', encoding="utf-8")
    credentials.chmod(0o600)
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))

    def provider_for_workspace(workspace_id: str) -> claude_messages.ClaudeProvider:
        return route_provider(
            "anthropic",
            tmp_path,
            wire,
            api_key=None,
            extra_kwargs={
                "client_params": {
                    "config": {
                        "workspace_id": workspace_id,
                        "authentication": {"type": "user_oauth", "credentials_path": str(credentials)},
                    },
                },
            },
        )

    with isolated_provider_environment():
        first, changed = provider_for_workspace("ws-A"), provider_for_workspace("ws-B")
        history = _user()
        initial = ModelRequest(messages=tuple(history))
        await run_loop(spec(first), history)
        frame = replace(initial, messages=tuple(history))
        now = time.time()
        assert assess_request_prompt_cache(first, frame, now=now).status is PromptCacheStatus.WARM
        assert history[-1].meta.request_identity == request_prefixes(first, initial)[-1]

        fork = SummaryFork(RequestSizer(first, "anthropic"), frame, 100_000, 4_096, False)
        prepare_warm = partial(
            prepare_fork_request,
            summary_prompt="Summarize.",
            summary_model_identity=first.identity,
            fork_only=True,
            clock=lambda: now,
        )
        warm, reason = prepare_warm(fork)
        assert reason is None
        assert warm is not None
        assert warm.overrides.warm_cache_only
        next_history = list(warm.messages)
        await run_loop(spec(first), next_history, request_template=warm)
        assert next_history[-1].meta.request_identity == request_prefixes(first, warm)[-1]
        replay = replace(initial, messages=tuple(next_history))
        assert assess_request_prompt_cache(first, replay, now=time.time()).status is PromptCacheStatus.WARM

        assert first.cache_route_key != changed.cache_route_key
        cold = assess_request_prompt_cache(changed, frame, now=now)
        assert (cold.status, cold.reason) == (PromptCacheStatus.COLD, "routing_mismatch")
        assert prepare_warm(replace(fork, sizer=RequestSizer(changed, "anthropic"))) == (None, "routing_key_mismatch")
    assert [sent.headers.get_list("anthropic-workspace-id") for sent in wire.requests] == [["ws-A"]] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id", "bound"),
    [
        ("anthropic", "claude-sonnet-5-6", True),
        ("anthropic", "claude-opus-5-6", True),
        ("anthropic", "claude-opus-6-0", True),
        ("vertexai_claude", "claude-sonnet-5-6", True),
        ("bedrock_claude", "anthropic.claude-sonnet-5-5", False),
    ],
)
async def test_replayed_thinking_whose_context_changed_is_dropped_where_the_route_takes_the_binding(
    tmp_path: Path,
    route: str,
    model_id: str,
    *,
    bound: bool,
) -> None:
    """A request whose earlier context changed drops the stale thinking instead of failing, on routes that accept it.

    Sonnet 5.6 checks replayed thinking against the system prompt, tools, and messages before it, which the date in
    MindRoom's system prompt, compaction, and replay limits change; Bedrock has not shown that it accepts the beta, so
    it sends no binding.
    """
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    await claude_turn(route_provider(route, tmp_path, wire, id=model_id), ModelRequest(messages=_user()))
    request, body = wire.requests[0], wire.body()
    if bound:
        assert request.headers["anthropic-beta"] == _THINKING_BINDING_BETA
        assert body["thinking"] == {"type": "adaptive", "block_binding": _DROP_STALE}
    else:
        assert "anthropic-beta" not in request.headers
        assert "thinking" not in body


_EARLIER_THINKING = {"type": "thinking", "thinking": "", "signature": "sig-earlier"}
_LOOP_THINKING = {"type": "thinking", "thinking": "", "signature": "sig-loop"}
_LOOP_REDACTED = {"type": "redacted_thinking", "data": "opaque"}
_LOOP_CALL = {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}}


def _two_turns_with_a_tool_loop() -> list[Message]:
    """An earlier answered turn, then the current turn's first tool call and its result, each reply with thinking."""
    call = {"id": "toolu_1", "type": "function", "function": {"name": "look", "arguments": "{}"}}
    return [
        *_user("First?"),
        Message(
            role="assistant",
            content="First answer.",
            provider_data={"claude_blocks": [dict(_EARLIER_THINKING), {"type": "text", "text": "First answer."}]},
        ),
        Message(role="user", content="Second?"),
        Message(
            role="assistant",
            tool_calls=[call],
            provider_data={"claude_blocks": [dict(_LOOP_THINKING), dict(_LOOP_REDACTED), dict(_LOOP_CALL)]},
        ),
        Message(role="tool", content="Seen.", tool_call_id="toolu_1"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id"),
    [("anthropic", "claude-sonnet-latest"), ("vertexai_claude", "custom-vertex-model")],
)
@pytest.mark.parametrize("authored", [False, True])
async def test_unrecognized_claude_replays_earlier_thinking_only_with_authored_binding(
    tmp_path: Path,
    route: str,
    model_id: str,
    *,
    authored: bool,
) -> None:
    """Unknown models need conservative replay but must not receive an unproven thinking option or beta."""
    thinking = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    extra_kwargs = {"thinking": thinking} if authored else {}
    provider = route_provider(route, tmp_path, wire, id=model_id, extra_kwargs=extra_kwargs)
    request = ModelRequest(messages=_two_turns_with_a_tool_loop())
    await claude_turn(provider, request)

    body = wire.body()
    assert body.get("thinking") == (thinking if authored else None)
    assert wire.requests[0].headers.get("anthropic-beta") == (_THINKING_BINDING_BETA if authored else None)
    assert [block["type"] for block in body["messages"][1]["content"]] == (
        ["thinking", "text"] if authored else ["text"]
    )
    assert provider.capabilities.strict_thinking_prefix is not None
    assert provider.capabilities.strict_thinking_prefix(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id", "extra_kwargs", "bound", "earlier_kept"),
    [
        pytest.param("anthropic", "claude-sonnet-5-6", {}, True, True, id="anthropic-bound"),
        pytest.param("vertexai_claude", "claude-sonnet-5-6", {}, True, True, id="vertex-bound"),
        pytest.param(
            "anthropic",
            "claude-opus-5-6",
            {
                "thinking": {"type": "between_tools"},
                "request_params": {"extra_body": {"thinking": {"type": "adaptive"}}},
            },
            True,
            True,
            id="raw-override-bound",
        ),
        pytest.param(
            "anthropic",
            "claude-sonnet-5-5",
            {"thinking": {"type": "between_tools"}},
            False,
            False,
            id="between-tools",
        ),
        pytest.param(
            "vertexai_claude",
            "claude-sonnet-5-5",
            {"thinking": {"type": "between_tools"}},
            False,
            False,
            id="vertex-between-tools",
        ),
        pytest.param(
            "anthropic",
            "claude-haiku-5-5",
            {"thinking": {"type": "disabled"}},
            False,
            False,
            id="haiku-disabled",
        ),
        pytest.param("bedrock_claude", "anthropic.claude-sonnet-5-5", {}, False, False, id="bedrock"),
        pytest.param("bedrock_claude", "anthropic.claude-mythos-5-1", {}, False, True, id="bedrock-mythos-5-1"),
        pytest.param("bedrock_claude", "anthropic.claude-mythos-5-10", {}, False, False, id="bedrock-mythos-5-10"),
        pytest.param("bedrock_claude", "anthropic.claude-fable-5-9-v1:0", {}, False, False, id="bedrock-fable-5-9"),
        pytest.param("bedrock_claude", _OPAQUE_BEDROCK_ARN, {}, False, False, id="bedrock-opaque"),
        pytest.param("anthropic", "claude-fable-5-9", {}, True, True, id="direct-fable-5-9"),
        pytest.param("anthropic", "minimax-m3", {}, False, True, id="third-party"),
        pytest.param(
            "bedrock_claude",
            "anthropic.claude-sonnet-5-5",
            {"thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}},
            True,
            True,
            id="bedrock-authored-binding",
        ),
        pytest.param(
            "bedrock_claude",
            "anthropic.claude-sonnet-5-5",
            {"thinking": {"type": "adaptive", "block_binding": None}},
            False,
            False,
            id="bedrock-null-binding",
        ),
        pytest.param("bedrock_claude", "anthropic.claude-sonnet-5", {}, False, True, id="bedrock-unchecked-model"),
    ],
)
async def test_a_request_without_the_binding_replays_thinking_only_inside_the_current_tool_loop(
    tmp_path: Path,
    route: str,
    model_id: str,
    extra_kwargs: dict[str, Any],
    *,
    bound: bool,
    earlier_kept: bool,
) -> None:
    """Where no binding is sent, a stale earlier block would fail the request, so earlier turns lose thinking.

    The API requires the current tool loop's thinking exactly as received and allows leaving out earlier turns'.
    An authored binding is the operator's choice and gets the beta it needs on every route, and a model the route
    does not check keeps every block.
    """
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    provider = route_provider(route, tmp_path, wire, id=model_id, extra_kwargs=extra_kwargs)
    await claude_turn(provider, ModelRequest(messages=_two_turns_with_a_tool_loop()))
    assistant_turns = [
        [{key: value for key, value in block.items() if key != "cache_control"} for block in message["content"]]
        for message in wire.body()["messages"]
        if message["role"] == "assistant"
    ]
    earlier = [{"type": "text", "text": "First answer."}]
    assert assistant_turns == [
        [_EARLIER_THINKING, *earlier] if earlier_kept else earlier,
        [_LOOP_THINKING, _LOOP_REDACTED, _LOOP_CALL],
    ]
    assert (wire.requests[0].headers.get("anthropic-beta") == _THINKING_BINDING_BETA) is bound
    assert ("block_binding" in (wire.body().get("thinking") or {})) is bound


@pytest.mark.asyncio
async def test_an_earlier_turn_of_only_thinking_is_left_out_whole(tmp_path: Path) -> None:
    """The API rejects an empty assistant turn, so one that had only thinking goes, and the user turns around it merge."""
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    thought = Message(role="assistant", provider_data={"claude_blocks": [dict(_EARLIER_THINKING)]})
    messages = [*_user("First?"), thought, Message(role="user", content="Second?")]
    await claude_turn(route_provider("bedrock_claude", tmp_path, wire), ModelRequest(messages=messages))
    (turn,) = wire.body()["messages"]
    assert turn["role"] == "user"
    assert [block["text"] for block in turn["content"]] == ["First?", "Second?"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "extra_kwargs", "overrides", "sent"),
    [
        pytest.param(
            "claude-fable-5-1",
            {"thinking": {"type": "adaptive", "display": "summarized"}},
            RequestOverrides(),
            {"type": "adaptive", "display": "summarized", "block_binding": _DROP_STALE},
            id="authored-adaptive",
        ),
        pytest.param(
            "claude-fable-5-2",
            {"thinking": {"type": "adaptive", "display": "summarized"}},
            RequestOverrides(),
            {"type": "adaptive", "display": "summarized", "block_binding": _DROP_STALE},
            id="authored-adaptive-fable-5-2",
        ),
        pytest.param(
            "claude-mythos-5-1",
            {},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": _DROP_STALE},
            id="checked-mythos-5-1",
        ),
        pytest.param(
            "claude-mythos-5-2",
            {},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": _DROP_STALE},
            id="checked-mythos-5-2",
        ),
        pytest.param(
            "claude-opus-5-6",
            {"thinking": {"type": "adaptive"}, "request_params": {"extra_body": {"thinking": {"type": "adaptive"}}}},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": _DROP_STALE},
            id="raw-override",
        ),
        pytest.param(
            "claude-haiku-5-5",
            {"thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
            id="authored-binding",
        ),
        pytest.param(
            "claude-haiku-5-5",
            {"thinking": {"type": "adaptive", "block_binding": {}}},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": {}},
            id="authored-default-binding",
        ),
        pytest.param(
            "claude-sonnet-5-6",
            {"thinking": {"type": "adaptive", "block_binding": None}},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": _DROP_STALE},
            id="authored-null-binding",
        ),
        pytest.param(
            "claude-opus-5",
            {"thinking": {"type": "adaptive", "block_binding": None}},
            RequestOverrides(),
            {"type": "adaptive"},
            id="unchecked-null-binding",
        ),
        pytest.param(
            "anthropic/claude-sonnet-5-6",
            {},
            RequestOverrides(),
            {"type": "adaptive", "block_binding": _DROP_STALE},
            id="gateway-id",
        ),
        pytest.param(
            "claude-sonnet-5-5",
            {"thinking": {"type": "between_tools"}},
            RequestOverrides(),
            {"type": "between_tools"},
            id="between-tools",
        ),
        pytest.param(
            "claude-sonnet-5-6",
            {},
            RequestOverrides(omit_thinking_setting=True),
            None,
            id="thinking-setting-omitted",
        ),
        pytest.param("claude-opus-5", {}, RequestOverrides(), None, id="unchecked-model"),
        *(
            pytest.param(
                model_id,
                {"thinking": {"type": "adaptive"}},
                RequestOverrides(),
                {"type": "adaptive"},
                id=model_id,
            )
            for model_id in ("anthropic/claude-opus-5-20260723", "anthropic/claude-opus-5-20260723:nitro")
        ),
    ],
)
async def test_the_thinking_binding_rides_on_adaptive_thinking_of_checked_models(
    tmp_path: Path,
    model_id: str,
    extra_kwargs: dict[str, Any],
    overrides: RequestOverrides,
    sent: dict[str, Any] | None,
) -> None:
    """The API rejects a binding beside other thinking types, an authored one is kept, and older models get none."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    provider = route_provider("anthropic", tmp_path, wire, id=model_id, extra_kwargs=extra_kwargs)
    await claude_turn(provider, ModelRequest(messages=_user(), overrides=overrides))
    assert wire.body().get("thinking") == sent
    bound = sent is not None and "block_binding" in sent
    assert (wire.requests[0].headers.get("anthropic-beta") == _THINKING_BINDING_BETA) is bound


@pytest.mark.asyncio
@pytest.mark.parametrize("event", ["message_start", "message_delta"])
async def test_a_reply_that_dropped_replayed_thinking_says_so_in_the_log(tmp_path: Path, event: str) -> None:
    """Count all dropped blocks, not allowed mismatches, and never log an unrecognized reason as text.

    The API reports them on ``message_start``, and on the final ``message_delta`` after a mid-stream fallback.
    """
    events = claude_stream_events(claude_message([{"type": "text", "text": "Hi."}]))
    reported = events[0]["message"] if event == "message_start" else events[-2]
    reported["input_transformations"] = [
        {"type": "thinking_dropped", "path": "messages.1.content.0", "reason": "prefix_binding_mismatch"},
        {"type": "thinking_dropped", "path": "messages.3.content.0", "reason": "model_binding_mismatch"},
        {"type": "thinking_mismatch_allowed", "path": "messages.5.content.0", "reason": "prefix_binding_mismatch"},
        {"type": "thinking_dropped", "path": "messages.7.content.0", "reason": "organization_binding_mismatch"},
        {"type": "thinking_dropped", "path": "messages.9.content.0", "reason": "end_user_binding_mismatch"},
        {"type": "thinking_dropped", "path": "messages.11.content.0", "reason": "synthetic_tool_result_echo"},
    ]
    wire = Wire(sse_response(events, named=True))
    with capture_logs() as logs:
        await claude_turn(route_provider("vertexai_claude", tmp_path, wire), ModelRequest(messages=_user()))
    (entry,) = [log for log in logs if log["event"] == "claude_replayed_thinking_dropped"]
    assert (entry["model_id"], entry["blocks"], entry["reasons"]) == (
        "claude-sonnet-5-6",
        5,
        [
            "end_user_binding_mismatch",
            "model_binding_mismatch",
            "organization_binding_mismatch",
            "prefix_binding_mismatch",
        ],
    )
    assert "synthetic_tool_result_echo" not in str(logs)


@pytest.mark.parametrize(
    ("route", "model_id", "checked"),
    [
        ("anthropic", "claude-fable-5-1", True),
        ("anthropic", "claude-fable-5-2", True),
        ("anthropic", "claude-mythos-5-1", True),
        ("vertexai_claude", "claude-mythos-5-1", True),
        ("anthropic", "claude-mythos-5-2", True),
        ("bedrock_claude", "anthropic.claude-opus-5-5", True),
        ("vertexai_claude", "claude-sonnet-5-6@20261001", True),
        ("anthropic", "anthropic/claude-haiku-5-5", True),
        ("bedrock_claude", "anthropic.claude-mythos-5-1", False),
        ("anthropic", "claude-fable-5", False),
        ("anthropic", "claude-mythos-preview", False),
        ("anthropic", "claude-nova-5-1", True),
        ("vertexai_claude", "publisher/opaque-model", True),
        ("anthropic", "claude-sonnet-4-5", False),
    ],
)
def test_the_thinking_prefix_check_reads_the_model_behind_route_decorated_ids(
    route: ClaudeRouteKind,
    model_id: str,
    *,
    checked: bool,
) -> None:
    """Fable and Mythos 5.1 and 5.2 and the 5.5 and 5.6 models check replayed thinking under every route's spelling.

    Bedrock does not check Mythos 5.1, and Fable 5 and older models are checked nowhere.
    """
    assert checks_thinking_prefix(model_id, route) is checked


@pytest.mark.parametrize(
    ("route", "model_id", "binding"),
    [
        ("anthropic", "claude-sonnet-5-6", True),
        ("vertexai_claude", "claude-sonnet-5-6", True),
        ("bedrock_claude", "anthropic.claude-sonnet-5-5", False),
        ("anthropic", "claude-opus-4-6", False),
    ],
)
def test_thinking_binding_requires_a_supported_route_and_release(
    route: ClaudeRouteKind,
    model_id: str,
    *,
    binding: bool,
) -> None:
    """Checking a thinking prefix does not imply the route accepts the binding beta."""
    assert supports_thinking_binding(model_id, route) is binding


@pytest.mark.parametrize(
    ("model_id", "forced"),
    [
        ("claude-fable-5-1", False),
        ("claude-fable-5-2", False),
        ("claude-mythos-5-1", False),
        ("claude-mythos-5-2", False),
        ("claude-opus-5-5", False),
        ("claude-sonnet-5-5", False),
        ("claude-opus-5-6", False),
        ("claude-sonnet-5-6", False),
        ("claude-fable-5", True),
        ("claude-opus-5", True),
        ("claude-haiku-5-5", True),
        ("arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0", True),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-5-v1:0", False),
        (_OPAQUE_BEDROCK_ARN, False),
        ("claude-opus-6-0", False),
        ("claude-sonnet-6-0", False),
        ("claude-nova-5-1", False),
    ],
)
def test_forced_tool_use_is_left_out_for_models_that_reject_it(model_id: str, *, forced: bool) -> None:
    """Fable and Mythos 5.1 and 5.2, and Opus and Sonnet 5.5 and 5.6 reject a forced tool call.

    Fable 5, Opus 5, and Haiku 5.5 accept one.
    """
    assert supports_forced_tool_use(model_id, manual_thinking=False) is forced


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "strict_sent", "url_suffix", "beta_header"),
    [
        ("anthropic", True, "/v1/messages", f"structured-outputs-2025-11-13,{_THINKING_BINDING_BETA}"),
        ("vertexai_claude", False, ":streamRawPredict", _THINKING_BINDING_BETA),
        ("bedrock_claude", True, "/v1/messages", None),
    ],
)
async def test_tool_definitions_send_each_schema_as_authored(
    tmp_path: Path,
    route: str,
    strict_sent: bool,
    url_suffix: str,
    beta_header: str | None,
) -> None:
    """Schemas go as authored, an unset description not at all, and a strict tool's objects closed where strict counts.

    A strict tool, on a route that takes it, closes its objects as strict tool use requires.

    The direct API adds the structured-outputs beta header for a strict tool; Bedrock sends the strict tool
    without one.
    """
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    provider = route_provider(route, tmp_path, wire, extra_kwargs={"cache_system_prompt": False})
    schema = {"type": "object", "properties": {"city": {"type": "string"}}}
    tools = [
        ToolSpec(
            name="unset",
            description=None,
            parameters=schema,
            strict=None,
        ),
        ToolSpec(
            name="gated",
            description="Gated.",
            parameters=schema,
            strict=True,
        ),
        ToolSpec(
            name="plain",
            description="Plain.",
            parameters=schema,
            strict=False,
        ),
    ]
    await claude_turn(provider, ModelRequest(messages=_user(), tools=tools))
    closed = {**schema, "additionalProperties": False}
    assert wire.body()["tools"] == [
        {"name": "gated", "description": "Gated.", "input_schema": closed if strict_sent else schema}
        | ({"strict": True} if strict_sent else {}),
        {"name": "plain", "description": "Plain.", "input_schema": schema},
        {"name": "unset", "input_schema": schema},
    ]
    request = wire.requests[0]
    assert str(request.url).endswith(url_suffix)
    assert request.headers.get("anthropic-beta") == beta_header


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude", "bedrock_claude"])
async def test_a_union_input_schema_reaches_claude_as_an_object_without_its_root_composition(
    tmp_path: Path,
    route: str,
) -> None:
    """Claude rejects ``anyOf``, ``allOf``, and ``oneOf`` at a schema's root, which an MCP tool with a union input has."""
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    provider = route_provider(route, tmp_path, wire, extra_kwargs={"cache_system_prompt": False})
    branch = {"type": "object", "properties": {"city": {"$ref": "#/$defs/city"}}, "required": ["city"]}
    union = {"anyOf": [branch, {"type": "object", "properties": {"zip": {"type": "string"}}}]}
    tools = [
        ToolSpec(
            name="lookup",
            description="Look up.",
            parameters={**union, "$defs": {"city": {"type": "string"}}},
            strict=None,
        ),
        ToolSpec(
            name="typed",
            description="Typed.",
            parameters={"type": "object", "oneOf": [branch], "allOf": []},
            strict=None,
        ),
    ]
    await claude_turn(provider, ModelRequest(messages=_user(), tools=tools))
    assert [tool["input_schema"] for tool in wire.body()["tools"]] == [
        {"type": "object", "$defs": {"city": {"type": "string"}}},
        {"type": "object"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_choice", "expected"),
    [("none", {"type": "none"}), (None, {"type": "any"})],
)
async def test_request_tool_choice_replaces_an_authored_one(
    tmp_path: Path,
    tool_choice: Literal["none"] | None,
    expected: dict[str, str],
) -> None:
    """A decision's ``none`` wins over ``request_params``, including the ``extra_body`` copy the SDK merges last."""
    wire = Wire(sse_reply([{"type": "text", "text": "{}"}]))
    authored = {"request_params": {"tool_choice": {"type": "auto"}, "extra_body": {"tool_choice": {"type": "any"}}}}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=authored)
    tools = [
        ToolSpec(
            name="get_weather",
            description="Forecast.",
            parameters={"type": "object", "properties": {}},
            strict=None,
        ),
    ]
    await claude_turn(provider, ModelRequest(messages=_user(), tools=tools, tool_choice=tool_choice))
    assert wire.body()["tool_choice"] == expected


@pytest.mark.asyncio
async def test_tool_choice_is_left_out_of_a_request_without_tools(tmp_path: Path) -> None:
    """The API rejects a tool choice without tools, so a decision request that offers none sends no choice."""
    wire = Wire(sse_reply([{"type": "text", "text": "{}"}]))
    await claude_turn(
        route_provider("anthropic", tmp_path, wire, extra_kwargs={"request_params": {"tool_choice": {"type": "any"}}}),
        ModelRequest(messages=_user()).without_tools(),
    )
    assert "tool_choice" not in wire.body()


@pytest.mark.asyncio
@pytest.mark.parametrize("native_source", ["extra_body", "mcp_servers", "function_extra_body"])
async def test_claude_native_tools_cannot_execute_during_decision(tmp_path: Path, native_source: str) -> None:
    """A decision turns tool selection off for server tools and MCP servers authored in raw request params too.

    The SDK merges ``extra_body`` over the named fields, so what it carries counts as offered. The reply keeps the
    authored choice and offers the same tools.
    """
    request_params: dict[str, Any] = {"tool_choice": {"type": "auto"}}
    extra_kwargs: dict[str, Any] = {"request_params": request_params}
    tools: list[ToolSpec] = []
    if native_source == "extra_body":
        request_params["extra_body"] = {
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "auto"},
        }
    elif native_source == "mcp_servers":
        request_params["mcp_servers"] = [{"type": "url", "url": "https://example.com/mcp", "name": "remote"}]
        extra_kwargs["betas"] = ["mcp-client-2025-04-04"]
    else:
        request_params["extra_body"] = {"tool_choice": {"type": "any"}}
        tools = [
            ToolSpec(
                name="lookup",
                description="Look it up.",
                parameters={"type": "object", "properties": {}},
                strict=None,
            ),
        ]
    wire = Wire(sse_reply([{"type": "text", "text": "{}"}]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=extra_kwargs)
    for tool_choice in ("none", None):
        await claude_turn(provider, ModelRequest(messages=_user(), tools=tools, tool_choice=tool_choice))

    decision, reply = wire.body(0), wire.body(1)
    assert decision["tool_choice"] == {"type": "none"}
    assert reply["tool_choice"] == {"type": "any" if native_source == "function_extra_body" else "auto"}
    assert (decision.get("tools"), decision.get("mcp_servers")) == (reply.get("tools"), reply.get("mcp_servers"))

    await claude_turn(provider, ModelRequest(messages=_user(), tools=tools).without_tools())
    draft = wire.body(2)
    if native_source == "function_extra_body":
        assert not draft.get("tools")
        assert "tool_choice" not in draft
    else:
        assert draft["tool_choice"] == {"type": "none"}


@pytest.mark.asyncio
@pytest.mark.parametrize("nested", [False, True], ids=["request-params", "extra-body"])
async def test_claude_mcp_url_path_reaches_the_wire_but_not_diagnostics(tmp_path: Path, nested: bool) -> None:
    """Keep a hosted MCP capability URL on the wire, but only its origin in diagnostics."""
    safe = {"type": "url", "url": "https://mcp.example.invalid", "name": "srv"}
    server = {**safe, "url": f"{safe['url']}/mcp/secret-cap-token"}
    params = {"mcp_servers": [server]}
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    adapter = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={
            "betas": ["mcp-client-2025-04-04"],
            "request_params": {"extra_body": params} if nested else params,
        },
    )
    log_dir = tmp_path / "requests"
    with isolated_provider_environment():
        await complete(pipeline_provider(adapter, log_dir=log_dir), ModelRequest(messages=_user()))

    assert wire.body()["mcp_servers"] == [server]
    safe_params = {"mcp_servers": [safe]}
    assert adapter.model_params["request_params"] == ({"extra_body": safe_params} if nested else safe_params)
    (log_file,) = log_dir.glob("*.jsonl")
    logged = log_file.read_text(encoding="utf-8")
    assert "secret-cap-token" not in logged
    record = json.loads(logged.splitlines()[0])
    assert record["body"]["mcp_servers"] == [safe]
    assert record["model_params"] == adapter.model_params


_COMPACTION_USAGE = {
    **CLAUDE_USAGE,
    "iterations": [
        {
            "type": "compaction",
            "input_tokens": 60_000,
            "output_tokens": 900,
            "cache_read_input_tokens": 600,
            "cache_creation_input_tokens": 0,
        },
        {
            "type": "message",
            "model": "claude-sonnet-5-6",
            "input_tokens": 2_000,
            "output_tokens": 9,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 50,
        },
    ],
}


@pytest.mark.asyncio
async def test_ephemeral_input_cannot_create_a_native_checkpoint(tmp_path: Path) -> None:
    """A live goal disables the edit and even an unexpected summary cannot enter the stored blocks."""
    checkpoint = {"type": "compaction", "content": "Turn-only goal.", "encrypted_content": "opaque"}
    wire = Wire(sse_reply([checkpoint, {"type": "text", "text": "Done."}], usage=_COMPACTION_USAGE))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": "https://openrouter.ai/api"})
    replay = native_settings(provider)
    assert replay is not None
    request = ModelRequest(messages=(Message(role="user", content="goal", ephemeral=True),), native_compaction=replay)
    turn = await claude_turn(provider, request)
    assert "context_management" not in wire.body(0)
    assert turn.message.meta.native_compaction is None
    assert checkpoint not in (turn.message.provider_data or {})["claude_blocks"]


@pytest.mark.asyncio
async def test_native_compaction_sends_the_edit_and_replays_the_recorded_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The request asks Claude to compact; the checkpoint it returns replaces the earlier prefix next time."""
    checkpoint = {"type": "compaction", "content": "Summary so far.", "encrypted_content": "opaque"}
    text = [{"type": "text", "text": part} for part in ("Do", "ne.")]
    patch_turn_clock(monkeypatch, 0, 0.25, 1, 2, 3)
    wire = Wire(
        sse_reply([checkpoint, *text], usage=_COMPACTION_USAGE),
        sse_reply([{"type": "text", "text": "Next."}]),
    )
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": "https://openrouter.ai/api"})
    replay = native_settings(provider, history_generation="gen-1")
    assert replay is not None
    assert replay.threshold == 60000
    assert native_settings(provider, threshold=1000) is None, "Claude needs at least 50,000 input tokens"
    assert native_settings(provider, history_generation="gen-2") != replay

    first = await claude_turn(
        provider,
        ModelRequest(
            messages=_user("Long history."),
            native_compaction=replay,
        ),
    )
    request = wire.requests[0]
    assert (request.url.host, request.url.path) == ("openrouter.ai", "/api/v1/messages")
    assert request.headers["anthropic-beta"] == f"compact-2026-01-12,{_THINKING_BINDING_BETA}"
    edit = wire.body(0)["context_management"]["edits"][0]
    assert (edit["type"], edit["trigger"], edit["pause_after_compaction"]) == (
        "compact_20260112",
        {"type": "input_tokens", "value": 60000},
        False,
    )
    state = first.message.meta.native_compaction
    assert isinstance(state, dict)
    assert (state["route"], state["threshold"], state["checkpoint_prefix"]) == (replay.route, 60000, True)
    assert state["items"] == [checkpoint, *text]
    metrics = first.message.metrics
    assert (metrics.tokens.input_tokens, metrics.tokens.output_tokens, metrics.tokens.total_tokens) == (
        62_000,
        909,
        62_909,
    )
    assert metrics.context == TokenCounts(input_tokens=2_000, cache_write_tokens=50)
    assert (metrics.decode_duration, metrics.decode_output_tokens) == (None, 0)

    messages = [*_user("Long history."), first.message, Message(role="user", content="Continue.")]
    second = await claude_turn(provider, ModelRequest(messages=messages, native_compaction=replay))
    turns = wire.body(1)["messages"]
    assert [turn["role"] for turn in turns] == ["assistant", "user"], "the checkpoint replaces the earlier user prefix"
    assert turns[0]["content"][0] == checkpoint
    assert second.message.meta.native_compaction == {
        "route": replay.route,
        "threshold": 60000,
        "checkpoint_prefix": True,
    }
    # The canonical history is untouched: the stored message still starts with its compaction block.
    assert (first.message.provider_data or {})["claude_blocks"][0]["type"] == "compaction"
    assert messages[0].content == "Be brief."


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude"])
async def test_native_compaction_prices_each_iteration_live_and_at_completion(tmp_path: Path, route: str) -> None:
    """Neither the 60,600-token nor the 2,050-token iteration crosses the tier on its own."""
    checkpoint = {"type": "compaction", "content": "Summary so far.", "encrypted_content": "opaque"}
    wire = Wire(sse_reply([checkpoint, {"type": "text", "text": "Done."}], usage=_COMPACTION_USAGE))
    options = {"base_url": "https://openrouter.ai/api"} if route == "anthropic" else {}
    adapter = route_provider(route, tmp_path, wire, extra_kwargs=options)
    provider = pipeline_provider(adapter)
    attempts: list[ProviderCall] = []
    request = ModelRequest(
        messages=_user("Long history."),
        native_compaction=native_settings(adapter),
        provider_call_sink=ProviderCallSink(record=attempts.append),
    )
    pricing = ModelPricing(input=1, output=0, tiers=[ModelPricingTier(above_input_tokens=62_000, input=5, output=0)])
    model = ModelConfig(provider=route, id=provider.identity.id, pricing=pricing)
    prices = model_prices(Config(models={"default": model}))

    with isolated_provider_environment():
        events = [event async for event in provider.stream(request)]
    live = [event.in_flight_call for event in events if isinstance(event, UsageReported) and not event.final]
    assert live
    for call in live:
        assert call is not None
        (priced,), unknown = price_provider_calls((call,), prices)
        assert (priced.cost_usd, unknown) == (pytest.approx(0.06265), False)
    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    cost, unknown, _ = price_run_usage(
        RunMetrics(tokens=finished.message.metrics.tokens),
        attempts,
        model_provider=provider.identity.provider,
        model_id=model.id,
        prices=prices,
    )
    assert (cost, unknown) == (pytest.approx(0.06265), False)


@pytest.mark.asyncio
async def test_direct_claude_compacts_without_streaming_or_reshaping_the_cached_prefix(tmp_path: Path) -> None:
    """Direct compaction keeps the warm envelope and returns the signed block and its billed iteration."""
    signed = {
        "type": "compaction",
        "content": "Earlier decisions.",
        "signature": "signed",
        "encrypted_content": "opaque",
        "tool_changes": [],
    }
    usage = {
        **dict.fromkeys(CLAUDE_USAGE, 0),
        "iterations": [
            {
                "type": "compaction",
                "input_tokens": 3,
                "output_tokens": 12,
                "cache_read_input_tokens": 8_000,
                "cache_creation_input_tokens": 0,
            },
        ],
    }
    wire = Wire(
        sse_reply([{"type": "text", "text": "Normal."}]),
        httpx.Response(200, json=claude_message([signed], stop_reason="compaction", usage=usage)),
        sse_reply([{"type": "text", "text": "Next."}]),
    )
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={
            "max_tokens": 128_000,
            "stop_sequences": ["END"],
            "thinking": {"type": "adaptive"},
            "request_params": {"extra_body": {"tool_choice": {"type": "any"}}},
        },
    )
    native = native_settings(provider, threshold=8_000)
    assert native is not None
    assert native.threshold == 8_000
    assert provider.capabilities.native_compaction_client_triggered
    assert provider.capabilities.native_compaction_on_demand
    assert native.route != native_compaction_route(
        provider=provider.identity.provider,
        model_id=provider.identity.id,
        endpoint="https://api.anthropic.com",
        history_generation="",
    )
    answer = Message(role="assistant", content="The original answer.")
    shows = AsyncMock()
    request = ModelRequest(
        messages=[*_user(), answer],
        native_compaction=native,
        output_schema=_Answer,
        tools=(ToolSpec(name="lookup", description="Look up a fact", parameters={"type": "object"}, strict=None),),
    )
    await claude_turn(provider, request)
    events = await claude_events(provider, replace(request, compact_on_demand=True, on_send=shows))
    [reported] = [event for event in events if isinstance(event, UsageReported)]
    assert reported.request_tokens == (reported.usage.tokens,)
    compacted = events[-1]
    assert isinstance(compacted, TurnCompleted)
    normal, compact = wire.body(0), wire.body(1)
    assert wire.requests[1].headers["anthropic-beta"].split(",").count("compact-2026-09-04") == 1
    assert wire.requests[1].extensions["timeout"]["read"] == 600.0
    assert compact.get("stream") is not True
    assert compact["compaction"]["type"] == "summarize"
    assert not {"tool_choice", "context_management", "stop_sequences", "output_config"}.intersection(compact)
    assert "context_management" not in normal
    assert normal["output_config"]["format"]["type"] == "json_schema"
    assert "compaction" not in normal
    assert normal["tool_choice"] == {"type": "any"}
    assert {k: compact[k] for k in ("model", "system", "tools", "thinking")} == {
        k: normal[k] for k in ("model", "system", "tools", "thinking")
    }
    assert compact["messages"] == normal["messages"][:-1]
    assert compact["messages"][-1]["role"] == "assistant"
    assert shows.await_args is not None
    assert shows.await_args.args[0]["compaction"] == compact["compaction"]
    state = compacted.message.meta.native_compaction
    assert isinstance(state, dict)
    assert state["items"] == [signed]
    assert compacted.stop_reason == "compaction"
    assert compacted.message.metrics.tokens == TokenCounts(
        input_tokens=3,
        output_tokens=12,
        cache_read_tokens=8_000,
        total_tokens=15,
    )
    anchor = replace(
        answer,
        provider_data={AFTER_CHECKPOINT_KEY: {"route": native.route, "basis": "verified-basis", "items": [signed]}},
    )
    await claude_turn(provider, replace(request, messages=(*_user(), anchor, Message(role="user", content="Next"))))
    assert wire.body()["messages"][0] == {"role": "assistant", "content": [signed]}
    assert answer.provider_data is None


@pytest.mark.asyncio
@pytest.mark.parametrize("shaping", ["format", "any", "tool"])
async def test_warm_claude_compaction_refuses_effective_reply_shaping(tmp_path: Path, shaping: str) -> None:
    """Removing structured output or forced tool choice would invalidate the warm conversation cache."""
    raw = (
        {"output_config": {"format": {"type": "json_schema", "schema": {"type": "object"}}}}
        if shaping == "format"
        else {"tool_choice": {"type": shaping, "name": "lookup"}}
    )
    overrides = raw if shaping == "format" else {"extra_body": raw}
    wire = Wire()
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs={"request_params": overrides})
    req = ModelRequest(
        messages=(*_user(), Message(role="assistant", content="Done.")),
        native_compaction=native_settings(model),
        compact_on_demand=True,
        overrides=RequestOverrides(warm_cache_only=True),
        on_send=AsyncMock(),
    )
    with pytest.raises(WarmCacheUnavailableError, match="reply_shaping_changes_cache"):
        await claude_turn(model, req)
    assert not wire.requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "owner"),
    [
        ("output_config", "request_params"),
        ("output_config", "extra_body"),
        ("output_config", "top_level"),
        ("thread", "request_params"),
        ("thread", "extra_body"),
    ],
)
async def test_incompatible_options_stop_replaying_signed_checkpoints_after_reload(
    tmp_path: Path,
    field: str,
    owner: str,
) -> None:
    """Thread selection and a remaining task budget both reject signed checkpoints on replay."""
    wire = Wire(sse_reply([{"type": "text", "text": "Continue."}]))
    native = native_settings(route_provider("anthropic", tmp_path, wire), threshold=8_000)
    assert native is not None
    anchor = Message(
        role="assistant",
        content="The canonical answer.",
        provider_data={
            AFTER_CHECKPOINT_KEY: {
                "route": native.route,
                "basis": "known",
                "items": [
                    {"type": "compaction", "content": "Checkpoint.", "signature": "signed"},
                ],
            },
        },
    )
    value = (
        {"type": "create"}
        if field == "thread"
        else {"task_budget": {"type": "tokens", "total": 10_000, "remaining": 0}}
    )
    output = {field: value}
    params = (
        {"request_params": {"extra_body": output}}
        if owner == "extra_body"
        else (output if owner == "top_level" else {"request_params": output})
    )
    reloaded = route_provider("anthropic", tmp_path, wire, extra_kwargs=params)
    replay = native_settings(reloaded, threshold=8_000)
    assert replay is None
    assert not reloaded.capabilities.native_compaction_on_demand
    await claude_turn(
        reloaded,
        ModelRequest(messages=(*_user(), anchor, *_user("Continue")[1:]), native_compaction=replay),
    )
    body = wire.body()
    assert body[field] == value
    assert "The canonical answer." in str(body["messages"])
    assert "Checkpoint." not in str(body["messages"])
    assert "context_management" not in body
    assert "compact-2026-09-04" not in wire.requests[0].headers.get("anthropic-beta", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["client_params", "request_params"])
async def test_direct_claude_native_compaction_keeps_operator_timeout(tmp_path: Path, owner: str) -> None:
    """An operator's shorter timeout wins even at max_tokens the SDK normally requires streaming for."""
    wire = Wire(httpx.Response(200, json=claude_message([], stop_reason="compaction")))
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs={"max_tokens": 128_000, owner: {"timeout": 7.0}})
    await claude_turn(
        model,
        ModelRequest(messages=_user(), native_compaction=native_settings(model), compact_on_demand=True),
    )
    assert wire.requests[0].extensions["timeout"]["read"] == 7.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "older_beta"),
    [
        pytest.param({"request_params": {"messages": []}}, False, id="raw-messages"),
        pytest.param({"request_params": {"extra_body": {"messages": []}}}, False, id="extra-messages"),
        pytest.param({"betas": ["compact-2026-01-12"]}, True, id="authored-beta"),
        pytest.param({"request_params": {"betas": ["compact-2026-01-12"]}}, True, id="raw-beta"),
        pytest.param({"default_headers": {"Anthropic-Beta": "compact-2026-01-12"}}, True, id="default-header"),
        pytest.param(
            {"request_params": {"extra_headers": {"anthropic-beta": "other-beta, compact-2026-01-12"}}},
            True,
            id="request-header",
        ),
        pytest.param(
            {"client_params": {"default_headers": {"ANTHROPIC-BETA": "compact-2026-01-12"}}},
            True,
            id="client-default-header",
        ),
    ],
)
async def test_direct_claude_skips_managed_compaction_with_an_incompatible_wire_override(
    tmp_path: Path,
    overrides: dict[str, Any],
    *,
    older_beta: bool,
) -> None:
    """MindRoom cannot prove the raw prefix, or negotiate both compaction protocols."""
    wire = Wire(sse_reply([{"type": "text", "text": "Done."}]))
    model = route_provider("anthropic", tmp_path, wire, extra_kwargs=overrides)
    assert not model.capabilities.native_compaction_on_demand
    assert not model.capabilities.native_compaction_client_triggered
    assert native_settings(model) is None
    await claude_turn(model, ModelRequest(messages=_user()))
    betas = wire.requests[0].headers.get("anthropic-beta", "").split(",")
    assert ("compact-2026-01-12" in betas) is older_beta
    assert "compact-2026-09-04" not in betas


def test_native_compaction_checkpoints_are_bound_to_the_endpoint(tmp_path: Path) -> None:
    """Two Messages endpoints do not share a checkpoint, even for the same Claude ID."""
    wire = Wire(sse_reply([]))
    direct = native_settings(route_provider("anthropic", tmp_path, wire))
    proxied = native_settings(
        route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": "https://openrouter.ai/api"}),
    )
    assert direct is not None
    assert proxied is not None
    assert direct.route != proxied.route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_params", "sent_id", "supported"),
    [
        ({"model": "claude-haiku-5-5"}, "claude-haiku-5-5", True),
        ({"model": "claude-haiku-4-5-20251001"}, "claude-haiku-4-5-20251001", False),
        ({"extra_body": {"model": "claude-haiku-4-5-20251001"}}, "claude-haiku-4-5-20251001", False),
        (
            {"model": "claude-haiku-4-5-20251001", "extra_body": {"model": "claude-haiku-5-5"}},
            "claude-haiku-5-5",
            True,
        ),
    ],
)
async def test_native_compaction_eligibility_uses_the_sent_model_id(
    tmp_path: Path,
    request_params: dict[str, Any],
    sent_id: str,
    *,
    supported: bool,
) -> None:
    """The model override determines eligibility without changing the configured model's checkpoint route."""
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    endpoint = {"base_url": "https://openrouter.ai/api"}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={**endpoint, "request_params": request_params})
    replay = native_settings(provider)
    await claude_turn(provider, ModelRequest(messages=_user(), native_compaction=replay))
    body = wire.body()
    assert body["model"] == sent_id
    assert provider.capabilities.native_compaction is supported
    assert ("context_management" in body) is supported
    if supported:
        assert replay is not None
        configured_model = route_provider("anthropic", tmp_path, wire, extra_kwargs=endpoint)
        assert replay == native_settings(configured_model)
    else:
        assert replay is None


@pytest.mark.asyncio
async def test_openrouter_messages_does_not_infer_capabilities_from_a_preset_name(tmp_path: Path) -> None:
    """A preset can reroute the request, even if its name looks like a Claude release."""
    model_id = "anthropic/claude-opus-4.5@preset/claude-opus-5-6"
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id=model_id,
        extra_kwargs={"base_url": "https://openrouter.ai/api", "thinking": {"type": "adaptive"}},
    )
    replay = native_settings(provider)
    await claude_turn(provider, ModelRequest(messages=_user(), native_compaction=replay))
    body = wire.body()
    assert body["model"] == model_id
    assert provider.capabilities.native_compaction is False
    assert replay is None
    assert "context_management" not in body
    assert body["thinking"] == {"type": "adaptive"}
    assert _THINKING_BINDING_BETA not in wire.requests[0].headers.get("anthropic-beta", "")
    assert body["max_tokens"] == 8192


def test_null_model_override_keeps_the_configured_checkpoint_id(tmp_path: Path) -> None:
    """A raw null cannot become a literal model name in the checkpoint route."""
    wire = Wire(sse_reply([]))
    direct = route_provider("anthropic", tmp_path, wire)
    override = route_provider("anthropic", tmp_path, wire, extra_kwargs={"request_params": {"model": None}})
    assert native_settings(direct) is not None
    assert native_settings(override) == native_settings(direct)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "sent"),
    [
        ("claude-opus-4-0", "claude-opus-6-0"),
        ("claude-opus-4-0", "claude-opus-4-6"),
        ("claude-sonnet-6-0", "anthropic/claude-opus-4.0"),
        ("claude-sonnet-6-0", "anthropic/claude-opus-4.1"),
    ],
)
async def test_sent_model_controls_claude_capabilities_and_wire_defaults(
    tmp_path: Path,
    configured: str,
    sent: str,
) -> None:
    """Overriding the model in the body applies the same capabilities and wire defaults as configuring it directly."""
    reply = sse_reply([{"type": "text", "text": "Hi."}])
    wire = Wire(reply)
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id=configured,
        extra_kwargs={"request_params": {"model": sent}},
    )
    direct_wire = Wire(reply)
    direct = route_provider("anthropic", tmp_path, direct_wire, id=sent)
    request = ModelRequest(messages=[*_user(), Message(role="assistant", content="First answer.")])
    await claude_turn(provider, request)
    await claude_turn(direct, request)

    body, direct_body = wire.body(), direct_wire.body()
    assert body["model"] == direct_body["model"] == sent
    assert body["max_tokens"] == direct_body["max_tokens"]
    assert body["messages"][-1]["role"] == direct_body["messages"][-1]["role"]
    assert wire.requests[0].headers.get("anthropic-beta") == direct_wire.requests[0].headers.get("anthropic-beta")
    caps, direct_caps = provider.capabilities, direct.capabilities
    assert caps.native_compaction is direct_caps.native_compaction
    assert caps.structured_output == direct_caps.structured_output
    assert caps.native_tool_search is direct_caps.native_tool_search
    assert (caps.strict_thinking_prefix is not None) == (direct_caps.strict_thinking_prefix is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize("routing", [{"fallbacks": [{"model": "claude-opus-4-6"}]}, {"models": ["claude-opus-4-6"]}])
async def test_openrouter_model_fallbacks_are_sent_without_managed_compaction(
    tmp_path: Path,
    routing: dict[str, Any],
) -> None:
    """Messages requests preserve OpenRouter's routing fields without sending a managed edit."""
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    provider = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="claude-sonnet-4-6",
        extra_kwargs={"base_url": "https://openrouter.ai/api", "request_params": {"extra_body": routing}},
    )
    replay = native_settings(provider)
    assert replay is None
    await claude_turn(provider, ModelRequest(messages=_user(), native_compaction=replay))
    body = wire.body()
    assert routing.items() <= body.items()
    assert "context_management" not in body
    unpinned = replace(provider, settings=replace(provider.settings, request_params=None))
    assert provider.cache_route_key != unpinned.cache_route_key


@pytest.mark.asyncio
async def test_openrouter_messages_cache_route_changes_with_provider_pin(tmp_path: Path) -> None:
    """A different upstream pin changes the route even when the endpoint and model stay the same."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    request = ModelRequest(messages=_user())
    keys = []
    for upstream in ("anthropic", "amazon-bedrock"):
        pin = {"only": [upstream]}
        provider = route_provider(
            "anthropic",
            tmp_path,
            wire,
            extra_kwargs={
                "base_url": "https://openrouter.ai/api",
                "request_params": {"extra_body": {"provider": pin}},
            },
        )
        await claude_turn(provider, request)
        assert wire.body()["provider"] == pin
        keys.append(provider.cache_route_key)
    assert keys[0] != keys[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["anthropic", "vertexai_claude"])
async def test_anthropic_and_vertex_fallbacks_keep_managed_compaction(tmp_path: Path, route: str) -> None:
    """Both managed compaction protocols select a beta SDK method that accepts `fallbacks`."""
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    fallbacks = [{"model": "claude-opus-4-6"}]
    provider = route_provider(
        route,
        tmp_path,
        wire,
        id="claude-sonnet-4-6",
        extra_kwargs={"request_params": {"fallbacks": fallbacks}},
    )
    await claude_turn(provider, ModelRequest(messages=_user(), native_compaction=native_settings(provider)))
    assert wire.body()["fallbacks"] == fallbacks
    if route == "anthropic":
        assert "context_management" not in wire.body()
        assert "compact-2026-09-04" in wire.requests[-1].headers["anthropic-beta"]
    else:
        assert wire.body()["context_management"]["edits"][0]["type"] == "compact_20260112"


@pytest.mark.asyncio
async def test_authored_compaction_edits_keep_their_policy_and_cannot_pause(tmp_path: Path) -> None:
    """A model that authored its own compaction edit replays checkpoints without MindRoom's trigger."""
    authored = {"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 80000}}]}
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"context_management": authored})
    assert provider.capabilities.native_compaction is False
    assert native_settings(provider) is None
    replay = native_settings(provider, allow_authored=True)
    assert replay is not None
    assert replay.threshold is None
    await claude_turn(provider, ModelRequest(messages=_user(), native_compaction=replay))
    assert wire.body()["context_management"] == authored
    assert wire.requests[0].headers["anthropic-beta"] == f"compact-2026-01-12,{_THINKING_BINDING_BETA}"

    paused = {"edits": [{"type": "compact_20260112", "pause_after_compaction": True}]}
    pausing = route_provider("anthropic", tmp_path, wire, extra_kwargs={"context_management": paused})
    with pytest.raises(ValueError, match="pause_after_compaction"):
        await claude_turn(pausing, ModelRequest(messages=_user()))


def test_bedrock_replays_no_native_checkpoints_even_with_an_authored_compaction_edit(tmp_path: Path) -> None:
    """Bedrock checkpoints have no endpoint to bind to, so neither MindRoom's trigger nor the authored policy replays."""
    authored = {"edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 80000}}]}
    provider = route_provider(
        "bedrock_claude",
        tmp_path,
        Wire(sse_reply([])),
        extra_kwargs={"context_management": authored},
    )
    assert provider.capabilities.native_compaction is False
    assert native_settings(provider, allow_authored=True) is None
    assert native_settings(provider, threshold=None, allow_authored=True) is None


@pytest.mark.asyncio
async def test_an_authored_context_edit_records_what_the_response_applied(tmp_path: Path) -> None:
    """A model authoring context editing keeps the edits each response applied with its message."""
    applied = {
        "applied_edits": [{"type": "clear_tool_uses_20250919", "cleared_tool_uses": 3, "cleared_input_tokens": 12000}],
    }
    wire = Wire(sse_reply([{"type": "text", "text": "Ok."}], context_management=applied))
    authored = {"edits": [{"type": "clear_tool_uses_20250919"}]}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"context_management": authored})
    completed = await claude_turn(provider, ModelRequest(messages=_user()))
    assert wire.body()["context_management"] == authored
    assert (completed.message.provider_data or {})["context_management"] == applied


@pytest.mark.asyncio
async def test_replay_drops_unsigned_thinking_from_a_cut_off_response(tmp_path: Path) -> None:
    """A stream that stopped mid-block stores an unsigned thinking block, which the API rejects on replay."""
    signed = {"type": "thinking", "thinking": "", "signature": "complete"}
    unsigned = {"type": "thinking", "thinking": "", "signature": ""}
    tool_use = {"type": "tool_use", "id": "toolu_save", "name": "save_file", "input": {"file_name": "notes.md"}}
    unfinished = {"type": "tool_use", "id": "toolu_shell", "name": "run_shell_command", "input": {}}
    stored: list[dict[str, Any]] = [signed, tool_use, unsigned, unfinished]
    wire = Wire(
        sse_reply([dict(block) for block in stored], stop_reason="max_tokens"),
        sse_reply([{"type": "text", "text": "Saved."}]),
    )
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs={"thinking": {"type": "adaptive"}})
    question = Message(role="user", content="Save the notes.")
    cut_off = (await claude_turn(provider, ModelRequest(messages=[question]))).message
    assert (cut_off.provider_data or {})["claude_blocks"] == stored
    # Only the save call ran; the cut-off shell call left no result.
    cut_off.tool_calls = [call for call in cut_off.tool_calls or [] if call["id"] == "toolu_save"]
    messages = [question, cut_off, Message(role="tool", tool_call_id="toolu_save", content="saved")]
    await claude_turn(provider, ModelRequest(messages=messages))
    assert wire.body()["messages"][1]["content"] == [signed, tool_use]
    assert (messages[1].provider_data or {})["claude_blocks"] == stored


@pytest.mark.asyncio
async def test_bedrock_session_credentials_are_resolved_for_every_request(tmp_path: Path) -> None:
    """A boto3 session re-resolves rotating credentials before each request, in the session's region."""

    class _Frozen:
        access_key = "AKIA-rotated"
        secret_key = "secret"  # noqa: S105 - synthetic test credential
        token = "session-token"  # noqa: S105 - synthetic test credential

    class _Credentials:
        def get_frozen_credentials(self) -> _Frozen:
            return _Frozen()

    class _Session:
        region_name = "eu-west-1"
        resolutions = 0

        def get_credentials(self) -> _Credentials:
            self.resolutions += 1
            return _Credentials()

    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    config = {
        "provider": "bedrock_claude",
        "id": "anthropic.claude-sonnet-5-5",
        "extra_kwargs": {"session": _Session()},
    }
    provider = provider_for(config, tmp_path, wire.client)
    await claude_turn(provider, ModelRequest(messages=_user()))
    await claude_turn(provider, ModelRequest(messages=_user()))
    session = provider.settings.session
    assert isinstance(session, _Session)
    assert session.resolutions == 2
    assert all(request.url.host == "bedrock-mantle.eu-west-1.api.aws" for request in wire.requests)


@pytest.mark.asyncio
async def test_a_bedrock_session_without_credentials_fails_the_request_with_the_fix(tmp_path: Path) -> None:
    """A boto3 session that resolves no credentials stops the request and says where AWS looks for them."""

    class _Session:
        region_name = "eu-west-1"

        def get_credentials(self) -> None:
            return None

    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    config = {
        "provider": "bedrock_claude",
        "id": "anthropic.claude-sonnet-5-5",
        "extra_kwargs": {"session": _Session()},
    }
    provider = provider_for(config, tmp_path, wire.client)
    with pytest.raises(ValueError, match=r"boto3 session has no credentials\. Check your AWS configuration"):
        await claude_turn(provider, ModelRequest(messages=_user()))
    assert wire.requests == []


def test_bedrock_static_keys_win_over_a_profile_and_the_ambient_chain_needs_no_region(tmp_path: Path) -> None:
    """Authored keys beat an authored profile; without keys or a region, a boto3 session resolves both itself."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    keys = {"aws_access_key": "AKIA-static", "aws_secret_key": "static-secret", "aws_profile": "dev"}
    with isolated_provider_environment():
        static = build_provider(
            ModelConfig(provider="bedrock_claude", id="anthropic.claude-sonnet-5-5", extra_kwargs=keys),
            runtime_paths,
        )
        ambient = build_provider(
            ModelConfig(provider="bedrock_claude", id="anthropic.claude-sonnet-5-5"),
            runtime_paths,
        )
    assert (static.settings.aws_access_key, static.settings.session) == ("AKIA-static", None)
    assert static.settings.aws_region is None
    assert isinstance(ambient.settings.session, boto3.session.Session)
    assert (ambient.settings.aws_access_key, ambient.settings.aws_region) == (None, None)


@pytest.mark.asyncio
async def test_build_provider_resolves_route_credentials_from_the_runtime_env(tmp_path: Path) -> None:
    """Project, region, and AWS credentials come from the runtime env when the config leaves them out."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    env = {
        "ANTHROPIC_VERTEX_PROJECT_ID": "env-project",
        "CLOUD_ML_REGION": "europe-west1",
        "AWS_ACCESS_KEY_ID": "env-access",
        "AWS_SECRET_ACCESS_KEY": "env-secret",
        "AWS_REGION": "us-west-2",
        "ANTHROPIC_VERTEX_BASE_URL": "https://vertex-gateway.example/v1",
    }
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env=env)
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    with isolated_provider_environment():
        direct = build_provider(
            ModelConfig(provider="anthropic", id="claude-sonnet-5-6", api_key="config-key"),
            runtime_paths,
        )
        await claude_turn(replace(direct, http_client=wire.client), ModelRequest(messages=_user()))
        assert wire.requests[-1].headers["x-api-key"] == "config-key"

        bedrock = build_provider(
            ModelConfig(provider="bedrock_claude", id="anthropic.claude-sonnet-5-5"),
            runtime_paths,
        )
        await claude_turn(replace(bedrock, http_client=wire.client), ModelRequest(messages=_user()))
        assert wire.requests[-1].url.host == "bedrock-mantle.us-west-2.api.aws"
        assert (bedrock.settings.aws_access_key, bedrock.settings.session) == ("env-access", None)

        vertex = build_provider(
            ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6", api_key="ignored"),
            runtime_paths,
        )
        assert (vertex.settings.project_id, vertex.settings.region, vertex.settings.api_key) == (
            "env-project",
            "europe-west1",
            None,
        )
        assert vertex.settings.base_url == "https://vertex-gateway.example/v1"
        assert vertex.identity.endpoint == "https://vertex-gateway.example/v1|env-project|europe-west1"
        assert (
            provider_for(
                {"provider": "vertexai_claude", "id": "claude-sonnet-5-6"},
                tmp_path,
                wire.client,
            ).settings.region
            is None
        )


def test_bedrock_reads_the_region_variables_in_the_order_aws_tools_read_them(tmp_path: Path) -> None:
    """Both region variables are tried in the process environment before either in ``.env``, as AWS tools try them."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    (tmp_path / ".env").write_text("AWS_REGION=us-west-2\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "data",
        process_env={"AWS_DEFAULT_REGION": "eu-central-1"},
    )
    keys = {"aws_access_key": "AKIA-static", "aws_secret_key": "static-secret"}
    with isolated_provider_environment():
        bedrock = build_provider(
            ModelConfig(provider="bedrock_claude", id="anthropic.claude-sonnet-5-5", extra_kwargs=keys),
            runtime_paths,
        )
    assert bedrock.settings.aws_region == "eu-central-1"


@pytest.mark.asyncio
async def test_the_direct_endpoint_is_client_params_then_base_url_then_anthropic_base_url(tmp_path: Path) -> None:
    """The endpoint is ``client_params.base_url``, else ``base_url`` (a root the SDK appends ``/v1`` to), else the env.

    A null or empty ``base_url`` or ``client_params.base_url`` sets no endpoint.
    """
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"ANTHROPIC_BASE_URL": "https://env-gateway.example/"},
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    params = {"client_params": {"base_url": "https://params-gateway.example"}}
    own = {"base_url": "https://gateway.example/anthropic/"}
    openrouter = {"base_url": "https://openrouter.ai/api/"}
    unset = (
        {"base_url": ""},
        {"base_url": None},
        {"client_params": {"base_url": ""}},
        {"client_params": {"base_url": None}},
    )
    with isolated_provider_environment():
        providers = [
            build_provider(
                ModelConfig(provider="anthropic", id="claude-sonnet-5-6", api_key="k", extra_kwargs=extra_kwargs),
                runtime_paths,
            )
            for extra_kwargs in (None, params, own, {**own, **params}, openrouter, *unset)
        ]
        for provider in providers:
            await claude_turn(replace(provider, http_client=wire.client), ModelRequest(messages=_user()))

    assert [(sent.url.host, sent.url.path) for sent in wire.requests] == [
        ("env-gateway.example", "/v1/messages"),
        ("params-gateway.example", "/v1/messages"),
        ("gateway.example", "/anthropic/v1/messages"),
        ("params-gateway.example", "/v1/messages"),
        ("openrouter.ai", "/api/v1/messages"),
        *[("env-gateway.example", "/v1/messages")] * len(unset),
    ]
    assert [provider.identity.endpoint for provider in providers] == [
        "https://env-gateway.example",
        "https://params-gateway.example",
        "https://gateway.example/anthropic",
        "https://params-gateway.example",
        "https://openrouter.ai/api",
        *["https://env-gateway.example"] * len(unset),
    ]
    keys = [provider.cache_route_key for provider in providers]
    assert len(set(keys)) == 4
    assert keys[1] == keys[3]  # The same client_params endpoint shadows the top-level setting.
    assert keys[5:] == [keys[0]] * len(unset)
    assert providers[1].settings.client_params == params["client_params"]
    # MindRoom allows its own compaction trigger on OpenRouter's Messages root, not arbitrary gateways.
    assert providers[2].capabilities.native_compaction is False
    assert providers[4].capabilities.native_compaction is True


def test_openrouter_versioned_base_url_does_not_enable_native_compaction(tmp_path: Path) -> None:
    """The Chat Completions base URL is not the Anthropic SDK's Messages root."""
    provider = route_provider(
        "anthropic",
        tmp_path,
        Wire(sse_reply([])),
        extra_kwargs={"base_url": "https://openrouter.ai/api/v1"},
    )
    assert provider.capabilities.native_compaction is False


def test_a_blank_exported_anthropic_base_url_keeps_the_direct_route_on_anthropics_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SDK reads ``ANTHROPIC_BASE_URL`` itself when given none, and would take a blank export as its endpoint."""
    config_path = tmp_path / "config.yaml"
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "data",
        process_env={"ANTHROPIC_BASE_URL": ""},
    )
    hide_provider_environment(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "")
    own = {"client_params": {"base_url": "https://own-gateway.example"}}
    default = build_provider(ModelConfig(provider="anthropic", id="claude-sonnet-5-6", api_key="k"), runtime_paths)
    configured = build_provider(
        ModelConfig(provider="anthropic", id="claude-sonnet-5-6", api_key="k", extra_kwargs=own),
        runtime_paths,
    )

    assert str(default._client().base_url).rstrip("/") == "https://api.anthropic.com"
    assert str(configured._client().base_url).rstrip("/") == "https://own-gateway.example"


@pytest.mark.parametrize(
    ("name", "setting", "value", "fix"),
    [
        ("ANTHROPIC_VERTEX_BASE_URL", "base_url", "https://vertex.example/v1", "unset it for the region's endpoint"),
        ("CLOUD_ML_REGION", "region", "europe-west1", "set a region"),
    ],
)
def test_a_blank_exported_vertex_endpoint_or_region_fails_the_build_and_names_the_variable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    setting: str,
    value: str,
    fix: str,
) -> None:
    """The Vertex SDK reads these itself when given none, and would build every request URL from a blank export."""
    config_path = tmp_path / "config.yaml"
    env = {"ANTHROPIC_VERTEX_PROJECT_ID": "p", "CLOUD_ML_REGION": "us-east5", name: ""}
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env=env)
    hide_provider_environment(monkeypatch)
    model = ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6")

    with pytest.raises(ValueError, match=f"{name} is exported blank, .*; {fix}"):
        build_provider(model, runtime_paths)
    # A value the model or the `.env` sets reaches the SDK, which then reads nothing from the environment.
    for extra_kwargs in ({setting: value}, {"client_params": {setting: value}}):
        build_provider(model.model_copy(update={"extra_kwargs": extra_kwargs}), runtime_paths)
    (tmp_path / ".env").write_text(f"{name}={value}\n", encoding="utf-8")
    env_file_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env=env)
    assert getattr(build_provider(model, env_file_paths).settings, setting) == value


@pytest.mark.asyncio
async def test_a_null_or_empty_vertex_project_or_region_falls_back_to_the_runtime_env(tmp_path: Path) -> None:
    """A null or empty ``project_id`` or ``region``, top-level or in ``client_params``, sets neither."""
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={"ANTHROPIC_VERTEX_PROJECT_ID": "env-project", "CLOUD_ML_REGION": "us-east5"},
    )
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    credentials = Credentials(token="unset-google-token")  # noqa: S106 - synthetic SDK credential
    unset = ({"project_id": "", "region": ""}, {"project_id": None, "region": None})
    with isolated_provider_environment():
        providers = [
            build_provider(
                ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6", extra_kwargs=extra_kwargs),
                runtime_paths,
            )
            for values in unset
            for extra_kwargs in (
                {**values, "client_params": {"credentials": credentials}},
                {"client_params": {**values, "credentials": credentials}},
            )
        ]
        for provider in providers:
            await claude_turn(replace(provider, http_client=wire.client), ModelRequest(messages=_user()))

    assert [str(sent.url) for sent in wire.requests] == [
        "https://us-east5-aiplatform.googleapis.com/v1/projects/env-project/locations/us-east5/publishers/anthropic/"
        "models/claude-sonnet-5-6:streamRawPredict",
    ] * len(providers)
    assert {provider.identity.endpoint for provider in providers} == {
        "https://us-east5-aiplatform.googleapis.com/v1|env-project|us-east5",
    }


def test_a_blank_exported_vertex_project_still_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Vertex SDK reads a blank project as unset and takes the credentials' project, so the build goes on."""
    config_path = tmp_path / "config.yaml"
    env = {"ANTHROPIC_VERTEX_PROJECT_ID": "", "CLOUD_ML_REGION": "us-east5"}
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env=env)
    hide_provider_environment(monkeypatch)

    vertex = build_provider(ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6"), runtime_paths)

    assert (vertex.settings.project_id, vertex.settings.region) == (None, "us-east5")


@pytest.mark.asyncio
async def test_client_params_override_route_settings_but_not_headers_or_the_http_client(tmp_path: Path) -> None:
    """``client_params`` may override any SDK client argument, while ``default_headers`` and the HTTP client win."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    direct = route_provider(
        "anthropic",
        tmp_path,
        wire,
        extra_kwargs={
            "default_headers": {"x-mindroom": "authored"},
            "client_params": {
                "api_key": "params-key",
                "base_url": "https://gateway.example/anthropic",
                "default_headers": {"x-mindroom": "params"},
                "http_client": object(),  # never used: requests go through the adapter's shared client
            },
        },
    )
    await claude_turn(direct, ModelRequest(messages=_user()))
    request = wire.requests[-1]
    assert str(request.url) == "https://gateway.example/anthropic/v1/messages"
    assert request.headers["x-api-key"] == "params-key"
    assert request.headers["x-mindroom"] == "authored"

    vertex = route_provider(
        "vertexai_claude",
        tmp_path,
        wire,
        extra_kwargs={
            "client_params": {"base_url": "https://vertex.example/v1", "project_id": "params-project", "region": "eu"},
        },
    )
    await claude_turn(vertex, ModelRequest(messages=_user()))
    assert str(wire.requests[-1].url) == (
        "https://vertex.example/v1/projects/params-project/locations/eu/publishers/anthropic/models/"
        "claude-sonnet-5-6:streamRawPredict"
    )
    # The endpoint identity names the endpoint the client reaches.
    assert (direct.identity.endpoint, vertex.identity.endpoint) == (
        "https://gateway.example/anthropic",
        "https://vertex.example/v1|params-project|eu",
    )

    bedrock = route_provider(
        "bedrock_claude",
        tmp_path,
        wire,
        extra_kwargs={"client_params": {"aws_region": "eu-central-1"}},
    )
    await claude_turn(bedrock, ModelRequest(messages=_user()))
    assert wire.requests[-1].url.host == "bedrock-mantle.eu-central-1.api.aws"
    gateway = route_provider(
        "bedrock_claude",
        tmp_path,
        wire,
        extra_kwargs={"client_params": {"aws_region": "eu-central-1", "base_url": "https://bedrock-gateway.example"}},
    )
    await claude_turn(gateway, ModelRequest(messages=_user()))
    assert wire.requests[-1].url.host == "bedrock-gateway.example"
    assert gateway.identity == bedrock.identity
    assert gateway.cache_route_key != bedrock.cache_route_key


@pytest.mark.asyncio
async def test_requests_keep_the_sdk_timeout_unless_the_model_authors_one(tmp_path: Path) -> None:
    """Every request streams, so the SDK's own limits apply until the model authors a timeout."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    request = ModelRequest(messages=_user())
    await claude_turn(route_provider("anthropic", tmp_path, wire), request)
    await claude_turn(route_provider("anthropic", tmp_path, wire, extra_kwargs={"timeout": 120.0}), request)
    assert [sent.extensions["timeout"] for sent in wire.requests] == [
        anthropic.DEFAULT_TIMEOUT.as_dict(),
        httpx.Timeout(120.0).as_dict(),
    ]


@pytest.mark.asyncio
async def test_vertex_discovers_ambient_google_credentials_once_per_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without configured credentials, ADC discovery runs once; every request reuses them and their project."""
    discoveries = 0

    def default(scopes: list[str]) -> tuple[Credentials, str]:
        nonlocal discoveries
        discoveries += 1
        assert scopes == ["https://www.googleapis.com/auth/cloud-platform"]
        return Credentials(token="ambient-token"), "adc-project"  # noqa: S106 - synthetic SDK credential

    monkeypatch.setattr(google.auth, "default", default)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    with isolated_provider_environment():
        built = build_provider(
            ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6", extra_kwargs={"region": "us-east5"}),
            runtime_paths,
        )
    assert built.google_credentials.credentials is None, "discovery waits for the first request"
    provider = replace(built, http_client=wire.client)
    await claude_turn(provider, ModelRequest(messages=_user()))
    await claude_turn(provider, ModelRequest(messages=_user()))
    assert discoveries == 1
    assert [request.headers["authorization"] for request in wire.requests] == ["Bearer ambient-token"] * 2
    assert all(request.url.path.startswith("/v1/projects/adc-project/locations/us-east5/") for request in wire.requests)


# What google-auth's requests transport reports when the token endpoint cannot be reached.
_REQUESTS_OAUTH_HOST_FAILURE = (
    "HTTPSConnectionPool(host='oauth2.googleapis.com', port=443): Max retries exceeded with url: /token "
    '(Caused by NameResolutionError("<urllib3.connection.HTTPSConnection object at 0x7f0>: '
    "Failed to resolve 'oauth2.googleapis.com' ([Errno -3] Temporary failure in name resolution)\"))"
)
_UNAVAILABLE_FINAL_MESSAGE = "⚠️ VertexAI unavailable — The model could not complete the reply. Try again shortly."


class _RefreshFailingCredentials(Credentials):
    """Credentials whose token refresh fails the way google-auth reports it."""

    def __init__(self, error: Exception) -> None:
        super().__init__(token=None)
        self.error = error

    def refresh(self, request: object) -> None:  # noqa: ARG002 - google-auth passes its transport
        raise self.error


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected", "status_code", "final_message"),
    [
        (
            google.auth.exceptions.TransportError("token endpoint unreachable"),
            ProviderUnavailable,
            None,
            _UNAVAILABLE_FINAL_MESSAGE,
        ),
        (
            google.auth.exceptions.TransportError(_REQUESTS_OAUTH_HOST_FAILURE),
            ProviderUnavailable,
            None,
            _UNAVAILABLE_FINAL_MESSAGE,
        ),
        (
            google.auth.exceptions.RefreshError("temporarily_unavailable", retryable=True),
            ProviderUnavailable,
            None,
            _UNAVAILABLE_FINAL_MESSAGE,
        ),
        (
            google.auth.exceptions.RefreshError("invalid_grant: Invalid JWT Signature."),
            AuthenticationFailed,
            401,
            "❌ Authentication failed",
        ),
    ],
    ids=["transport", "transport-requests-message", "retryable-refresh", "rejected-credentials"],
)
async def test_vertex_token_refresh_failures_map_to_the_shared_provider_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
    expected: type[ProviderError],
    status_code: int | None,
    final_message: str,
) -> None:
    """A network failure while minting the Vertex token is retryable and ends as temporary unavailability.

    Rejected credentials end as an authentication failure.
    """
    monkeypatch.setattr(google.auth, "default", lambda scopes: (_RefreshFailingCredentials(failure), "adc-project"))  # noqa: ARG005
    config_path = tmp_path / "config.yaml"
    config_path.write_text("router:\n  model: default\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(config_path=config_path, storage_path=tmp_path / "data", process_env={})
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    with isolated_provider_environment():
        built = build_provider(
            ModelConfig(provider="vertexai_claude", id="claude-sonnet-5-6", extra_kwargs={"region": "us-east5"}),
            runtime_paths,
        )
    provider = replace(built, http_client=wire.client)
    with pytest.raises(expected) as raised:
        await claude_turn(provider, ModelRequest(messages=_user()))
    assert type(raised.value) is expected
    assert raised.value.status_code == status_code
    assert raised.value.__cause__ is failure
    assert wire.requests == []
    assert describe_reply_error(raised.value).plain_text.startswith(final_message)


def _markers(payload: object) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        found = [payload["cache_control"]] if "cache_control" in payload else []
        return found + [marker for value in payload.values() for marker in _markers(value)]
    if isinstance(payload, list):
        return [marker for item in payload for marker in _markers(item)]
    return []


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["shorten", "extend", "request_params", "extra_body", "disabled"])
async def test_request_cache_ttl_only_changes_the_automatic_ladder(tmp_path: Path, mode: str) -> None:
    """A write TTL changes automatic markers without changing the context key or any authored marker."""
    long = {"type": "ephemeral", "ttl": "1h"}
    settings: dict[str, Any] = {
        "extended_cache_time": mode != "extend",
        "cache_system_prompt": mode != "disabled",
    }
    if mode == "request_params":
        settings["request_params"] = {"cache_control": long}
    elif mode == "extra_body":
        settings["request_params"] = {"extra_body": {"cache_control": long}}
    wire = Wire(sse_reply([{"type": "text", "text": "Hello."}]))
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=settings)
    normal = ModelRequest(messages=(Message(role="system", content="Shared instructions."), *_user()))
    override = replace(normal, overrides=RequestOverrides(prompt_cache_ttl="1h" if mode == "extend" else "5m"))
    assert provider.context_key(override) == provider.context_key(normal)
    await claude_turn(provider, override)
    body = wire.body()
    if mode in ("request_params", "extra_body"):
        assert body["cache_control"] == long
        assert body["system"][0]["cache_control"] == long
    elif mode == "disabled":
        assert not _markers(body)
    else:
        assert _markers(body) == [long if mode == "extend" else {"type": "ephemeral"}] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["schema", "tool-input"])
async def test_tool_data_named_cache_control_does_not_override_the_write_ttl(tmp_path: Path, location: str) -> None:
    """Neither an SDK-supplied schema property nor a replayed tool argument is a breakpoint."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hello."}]))
    tool = {"name": "look", "input_schema": {"type": "object", "properties": {"cache_control": {"type": "string"}}}}
    settings = {"request_params": {"extra_body": {"tools": [tool]}}} if location == "schema" else {}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=settings)
    messages = [Message(role="system", content="Shared instructions."), *_two_turns_with_a_tool_loop()]
    if location == "tool-input":
        assert messages[-2].provider_data is not None
        messages[-2].provider_data["claude_blocks"][-1]["input"] = {"cache_control": "tool data"}
    await claude_turn(provider, ModelRequest(messages=messages, overrides=RequestOverrides(prompt_cache_ttl="5m")))

    body = wire.body()
    if location == "schema":
        assert body["tools"] == [tool]
    else:
        assert body["messages"][-2]["content"][-1]["input"] == {"cache_control": "tool data"}
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
@pytest.mark.parametrize("authored_in", ["extra_body", "replaced-system", "message", "tool-result"])
async def test_only_a_surviving_authored_breakpoint_keeps_the_generated_tool_marker_at_one_hour(
    tmp_path: Path,
    authored_in: str,
) -> None:
    """Putting a generated 5m tool before an authored 1h block is invalid on the Messages wire."""
    long = {"type": "ephemeral", "ttl": "1h"}
    blocks = [{"type": "text", "text": "Authored content.", "cache_control": long}]
    wire = Wire(sse_reply([{"type": "text", "text": "Hello."}]))
    extra = {"request_params": {"extra_body": {"system": blocks}}} if authored_in == "extra_body" else {}
    if authored_in == "replaced-system":
        extra = {"request_params": {"system": blocks}}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=extra)
    messages = _user() if extra else [Message(role="user", content=blocks)]
    if authored_in == "tool-result":
        messages = [Message(role="system", content="Shared instructions."), *_two_turns_with_a_tool_loop()]
        messages[-1].content = blocks
    request = ModelRequest(
        messages=messages,
        tools=(ToolSpec(name="lookup", description=None, parameters={"type": "object"}, strict=None),),
        overrides=RequestOverrides(prompt_cache_ttl="5m"),
    )
    await claude_turn(provider, request)
    body = wire.body()
    if authored_in == "tool-result":
        assert body["messages"][-1]["content"][0]["content"] == blocks
        assert body["system"][0]["cache_control"] == long
        assert len(_markers(body)) <= 4
    elif authored_in == "replaced-system":
        short = {"type": "ephemeral"}
        assert body["system"] == [{"type": "text", "text": "Be brief.", "cache_control": short}]
        assert body["tools"][0]["cache_control"] == short
    else:
        assert (body["system"] if extra else body["messages"][0]["content"]) == blocks
        assert body["tools"][0]["cache_control"] == long


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_count", [2, 4])
async def test_sdk_tool_markers_share_the_ladder_budget(tmp_path: Path, tool_count: int) -> None:
    """Reserve space for authored tools before adding system and message breakpoints."""
    marker = {"type": "ephemeral", "ttl": "1h"}
    tools = [
        {"name": f"tool_{index}", "input_schema": {"type": "object"}, "cache_control": marker}
        for index in range(tool_count)
    ]
    wire = Wire(sse_reply([{"type": "text", "text": "Hello."}]))
    settings = {"request_params": {"extra_body": {"tools": tools}}}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=settings)
    messages = [*_user(), Message(role="assistant", content="Hi."), Message(role="user", content="Follow-up.")]
    await claude_turn(provider, ModelRequest(messages=messages))

    body = wire.body()
    assert body["tools"] == tools
    assert len(_markers(body)) == 4
    assert ("cache_control" in body["system"][0]) is (tool_count == 2)
    assert ("cache_control" in body["messages"][-1]["content"][-1]) is (tool_count == 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", sorted(ROUTE_CONFIGS))
@pytest.mark.parametrize("cache", ["extended", "short", "disabled"])
async def test_the_stable_prompt_stays_cacheable_when_the_turn_context_changes(
    tmp_path: Path,
    route: str,
    cache: str,
) -> None:
    """The stable system message is its own marked block, so a new date in the turn part reuses the cached prefix."""
    settings = {"extended_cache_time": cache == "extended", "cache_system_prompt": cache != "disabled"}
    bodies = []
    for day in ("Monday", "Tuesday"):
        wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
        (tmp_path / day).mkdir()
        provider = route_provider(route, tmp_path / day, wire, extra_kwargs=settings)
        messages = [
            Message(role="system", content="Shared instructions."),
            Message(role="system", content=f"Current date: {day}"),
            Message(role="user", content="First request."),
            Message(role="assistant", content="First answer."),
            Message(role="user", content="Follow-up request."),
        ]
        await claude_turn(provider, ModelRequest(messages=messages))
        bodies.append(wire.body())

    monday, tuesday = bodies
    if cache == "disabled":
        assert _markers(monday) == []
        return
    cache_control = {"type": "ephemeral", **({"ttl": "1h"} if cache == "extended" else {})}
    assert monday["system"][0] == tuesday["system"][0]
    assert monday["system"][0] == {"type": "text", "text": "Shared instructions.", "cache_control": cache_control}
    assert "cache_control" not in monday["system"][1]
    assert monday["system"][1] != tuesday["system"][1]
    assert monday["messages"][-1]["content"][-1]["cache_control"] == cache_control
    assert len(_markers(monday)) <= 4


def _without_moving_marker(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the messages without the cache marker on the last block, which moves to the next turn's last block."""
    *earlier, last = json.loads(json.dumps(messages))
    assert last["content"][-1].pop("cache_control")
    return [*earlier, last]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", sorted(ROUTE_CONFIGS))
async def test_the_next_turn_resends_the_cached_prefix_byte_for_byte(tmp_path: Path, route: str) -> None:
    """A follow-up turn resends the tools, system, and earlier messages as sent, under the same version and betas.

    Only the message cache marker moves to the new last turn; the API matches a cached prefix by content, not by its
    markers. Each turn's usage, cache reads and writes included, reaches the turn's metrics.
    """
    wire = Wire(
        sse_reply([{"type": "text", "text": "First answer."}]),
        sse_reply([{"type": "text", "text": "Second answer."}], usage={**CLAUDE_USAGE, "cache_read_input_tokens": 30}),
    )
    provider = route_provider(route, tmp_path, wire)
    tools = [ToolSpec(name="pick", description="Pick.", parameters={"type": "object", "properties": {}}, strict=None)]
    history = _user("First request.")
    first = await claude_turn(provider, ModelRequest(messages=history, tools=tools))
    history = [*history, first.message, Message(role="user", content="Follow-up request.")]
    second = await claude_turn(provider, ModelRequest(messages=history, tools=tools))

    one, two = wire.body(0), wire.body(1)
    assert json.dumps(one["tools"]) == json.dumps(two["tools"])
    assert json.dumps(one["system"]) == json.dumps(two["system"])
    sent = len(one["messages"])
    assert json.dumps(_without_moving_marker(one["messages"])) == json.dumps(two["messages"][:sent])
    for name in ("anthropic-version", "anthropic-beta"):
        assert wire.requests[0].headers.get(name) == wire.requests[1].headers.get(name)
    versions = [
        body.get("anthropic_version") if route == "vertexai_claude" else request.headers["anthropic-version"]
        for body, request in zip((one, two), wire.requests, strict=True)
    ]
    assert versions == ["2026-10-21", "2026-10-21"]
    tokens = (first.message.metrics.tokens, second.message.metrics.tokens)
    assert [(t.cache_read_tokens, t.cache_write_tokens) for t in tokens] == [(5, 3), (30, 3)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authored_system",
    [
        "Authored system.",
        [{"type": "text", "text": "Authored system."}],
        [{"type": "text", "text": "Authored system.", "cache_control": {"type": "ephemeral"}}],
    ],
    ids=["string", "unmarked-blocks", "marked-blocks"],
)
async def test_a_raw_system_override_goes_as_authored_without_a_system_message(
    tmp_path: Path,
    authored_system: str | list[dict[str, Any]],
) -> None:
    """Without a system message, ``request_params.system`` reaches the API unchanged, its cache markers included."""
    wire = Wire(sse_reply([{"type": "text", "text": "Hi."}]))
    settings = {"cache_system_prompt": True, "extended_cache_time": True, "request_params": {"system": authored_system}}
    provider = route_provider("anthropic", tmp_path, wire, extra_kwargs=settings)
    await claude_turn(provider, ModelRequest(messages=[Message(role="user", content="Hello")]))
    assert wire.body()["system"] == authored_system


def test_strict_thinking_prefix_capability_matches_route_and_request_binding(tmp_path: Path) -> None:
    """Prefix-checked Claude routes report strict_thinking_prefix iff thinking is active without drop_block."""
    wire = Wire(sse_reply([{"type": "text", "text": "ok"}]))
    req = ModelRequest(messages=_user())
    omit_req = ModelRequest(messages=_user(), overrides=RequestOverrides(omit_thinking_setting=True))

    bedrock = route_provider("bedrock_claude", tmp_path, wire, id="anthropic.claude-sonnet-5-5")
    assert bedrock.capabilities.strict_thinking_prefix is not None
    assert bedrock.capabilities.strict_thinking_prefix(req) is True

    bedrock_disabled = route_provider(
        "bedrock_claude",
        tmp_path,
        wire,
        id="anthropic.claude-sonnet-5-5",
        extra_kwargs={"thinking": {"type": "disabled"}},
    )
    assert bedrock_disabled.capabilities.strict_thinking_prefix is not None
    assert bedrock_disabled.capabilities.strict_thinking_prefix(req) is False

    bedrock_unchecked = route_provider("bedrock_claude", tmp_path, wire, id="anthropic.claude-mythos-5-1")
    assert bedrock_unchecked.capabilities.strict_thinking_prefix is None

    opus_4_6 = route_provider("anthropic", tmp_path, wire, id="claude-opus-4-6")
    assert opus_4_6.capabilities.native_compaction
    assert opus_4_6.capabilities.strict_thinking_prefix is None

    direct = route_provider("anthropic", tmp_path, wire, id="claude-sonnet-5-6")
    assert direct.capabilities.strict_thinking_prefix is not None
    assert direct.capabilities.strict_thinking_prefix(req) is False
    assert direct.capabilities.strict_thinking_prefix(omit_req) is True

    direct_manual = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="claude-sonnet-5-6",
        extra_kwargs={"thinking": {"type": "enabled", "budget_tokens": 2048}},
    )
    assert direct_manual.capabilities.strict_thinking_prefix is not None
    assert direct_manual.capabilities.strict_thinking_prefix(req) is True

    direct_error_binding = route_provider(
        "anthropic",
        tmp_path,
        wire,
        id="claude-sonnet-5-6",
        extra_kwargs={"thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}}},
    )
    assert direct_error_binding.capabilities.strict_thinking_prefix is not None
    assert direct_error_binding.capabilities.strict_thinking_prefix(req) is True

    vertex = route_provider("vertexai_claude", tmp_path, wire, id="claude-sonnet-5-6")
    assert vertex.capabilities.strict_thinking_prefix is not None
    assert vertex.capabilities.strict_thinking_prefix(req) is False
    assert vertex.capabilities.strict_thinking_prefix(omit_req) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model_id", "pruned"),
    [
        pytest.param("bedrock_claude", "anthropic.claude-sonnet-5-5", False, id="bedrock-strict-preserves-prefix"),
        pytest.param("anthropic", "claude-sonnet-5-6", True, id="anthropic-drop-block-prunes"),
    ],
)
async def test_in_turn_tool_image_pruning_respects_claude_thinking_prefix_binding(
    tmp_path: Path,
    route: str,
    model_id: str,
    *,
    pruned: bool,
) -> None:
    """Crossing 31 screenshots keeps the exact wire prefix on Bedrock and still prunes with Anthropic drop_block."""
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC",
    )
    replies = [
        *(
            sse_reply(
                [
                    {"type": "thinking", "thinking": f"step {i}", "signature": f"sig-{i}"},
                    {"type": "tool_use", "id": f"toolu_{i:02d}", "name": "snap", "input": {}},
                ],
                stop_reason="tool_use",
            )
            for i in range(1, 32)
        ),
        sse_reply([{"type": "text", "text": "Done."}]),
    ]
    wire = Wire(*replies)
    provider = route_provider(route, tmp_path, wire, id=model_id)
    counter = 0

    def snap() -> ToolValue:
        """Capture one screenshot."""
        nonlocal counter
        counter += 1
        return ToolValue(
            content=f"shot {counter}",
            images=[Image(id=f"shot-{counter}", content=png, mime_type="image/png")],
        )

    messages = _user("Capture 31 shots.")
    await run_loop(
        spec(provider, toolkit(snap)),
        messages,
        hooks=LoopHooks(before_request=(_prune_in_turn_tool_images_hook(provider),)),
        request_template=EMPTY_REQUEST,
    )

    body_30, body_31 = wire.body(30), wire.body(31)
    images_31 = [
        block
        for message in body_31["messages"]
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "image"
    ]
    sigs_31 = [
        block["signature"]
        for message in body_31["messages"]
        if message["role"] == "assistant"
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "thinking"
    ]
    assert sigs_31 == [f"sig-{i}" for i in range(1, 32)]
    if pruned:
        assert body_31["thinking"]["block_binding"] == _DROP_STALE
        assert len(images_31) == 2
        assert PRUNED_MEDIA_FOLLOW_UP_TEXT in json.dumps(body_31["messages"])
    else:
        assert "block_binding" not in (body_31.get("thinking") or {})
        assert len(images_31) == 31

        sent = len(body_30["messages"])
        assert json.dumps(_without_cache_control(body_30["messages"])) == json.dumps(
            _without_cache_control(body_31["messages"][:sent]),
        )
        assert PRUNED_MEDIA_FOLLOW_UP_TEXT not in json.dumps(body_31["messages"])


def _without_cache_control(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            **msg,
            "content": [
                {k: v for k, v in block.items() if k != "cache_control"} if isinstance(block, dict) else block
                for block in msg["content"]
            ],
        }
        for msg in msgs
    ]


@pytest.mark.asyncio
async def test_in_turn_tool_image_pruning_preserves_prefix_after_failover_to_bedrock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failing over mid-turn from a non-strict primary to strict Bedrock preserves all images and signed thinking."""
    monkeypatch.setattr(fallback_stage, "_COOLDOWN_UNTIL", {})
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC",
    )

    def _tool_reply(step: int) -> httpx.Response:
        return sse_reply(
            [
                {"type": "thinking", "thinking": f"step {step}", "signature": f"sig-{step}"},
                {"type": "tool_use", "id": f"toolu_{step:02d}", "name": "snap", "input": {}},
            ],
            stop_reason="tool_use",
        )

    overloaded = httpx.Response(
        529,
        json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
    )
    primary_wire = Wire(_tool_reply(1), overloaded)
    bedrock_wire = Wire(*(_tool_reply(i) for i in range(2, 32)), sse_reply([{"type": "text", "text": "Done."}]))

    primary = route_provider("anthropic", tmp_path, primary_wire, id="claude-sonnet-5-6")
    bedrock = route_provider("bedrock_claude", tmp_path, bedrock_wire, id="anthropic.claude-sonnet-5-5")
    provider = WrappedProvider(
        primary,
        partial(
            fallback_stream,
            model_name="primary",
            chain=(ChainModel("bedrock", None, lambda: bedrock, "bedrock"),),
            cooldown_key="primary",
        ),
    )
    assert provider.capabilities.strict_thinking_prefix is not None
    assert provider.capabilities.strict_thinking_prefix(ModelRequest(messages=_user())) is False

    counter = 0

    def snap() -> ToolValue:
        """Capture one screenshot."""
        nonlocal counter
        counter += 1
        return ToolValue(
            content=f"shot {counter}",
            images=[Image(id=f"shot-{counter}", content=png, mime_type="image/png")],
        )

    messages = _user("Capture 31 shots across failover.")
    await run_loop(
        spec(provider, toolkit(snap)),
        messages,
        hooks=LoopHooks(before_request=(_prune_in_turn_tool_images_hook(provider),)),
        request_template=EMPTY_REQUEST,
    )

    assert len(primary_wire.requests) == 2
    assert len(bedrock_wire.requests) == 31
    assert any(not msg.from_history and msg.meta.fallback_model == "bedrock" for msg in messages)

    body_30, body_31 = bedrock_wire.body(29), bedrock_wire.body(30)
    images_31 = [
        block
        for message in body_31["messages"]
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "image"
    ]
    sigs_31 = [
        block["signature"]
        for message in body_31["messages"]
        if message["role"] == "assistant"
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "thinking"
    ]
    assert "block_binding" not in (body_31.get("thinking") or {})
    assert len(images_31) == 31
    assert sigs_31 == [f"sig-{i}" for i in range(1, 32)]
    sent = len(body_30["messages"])
    assert json.dumps(_without_cache_control(body_30["messages"])) == json.dumps(
        _without_cache_control(body_31["messages"][:sent]),
    )
    assert PRUNED_MEDIA_FOLLOW_UP_TEXT not in json.dumps(body_31["messages"])


def _message_breakpoints(body: dict[str, Any]) -> tuple[list[tuple[str, Any]], list[int]]:
    """Flatten the conversation, separating breakpoint positions from the content they cache."""
    blocks, markers = [], []
    for turn in body["messages"]:
        content = turn.get("content") or []
        for block in content if isinstance(content, list) else [{"text": content}]:
            blocks.append((turn["role"], {key: value for key, value in block.items() if key != "cache_control"}))
            if "cache_control" in block:
                markers.append(len(blocks))
    return blocks, markers


def _cached_message_prefixes(wire: Wire) -> list[int]:
    """Read the longest stored prefix among the 20 positions each marker checks, then write at the new markers."""
    entries: set[str] = set()
    reads: list[int] = []
    for index in range(len(wire.requests)):
        blocks, markers = _message_breakpoints(wire.body(index))
        prefixes = [json.dumps(blocks[:end], sort_keys=True) for end in range(len(blocks) + 1)]
        reads.append(
            max(
                (end for mark in markers for end in range(max(0, mark - 19), mark + 1) if prefixes[end] in entries),
                default=0,
            ),
        )
        entries.update(prefixes[mark] for mark in markers)
    return reads


def _picture_reply(route: str, index: int | None = None) -> httpx.Response:
    if route != "openrouter":
        if index is None:
            return sse_reply([{"type": "text", "text": "Done."}])
        return sse_reply(
            [{"type": "tool_use", "id": f"toolu_{index}", "name": "snap", "input": {}}],
            stop_reason="tool_use",
        )
    delta: dict[str, Any] = {"role": "assistant", "content": "Done." if index is None else ""}
    if index is not None:
        delta["tool_calls"] = [
            {"index": 0, "id": f"call_{index}", "type": "function", "function": {"name": "snap", "arguments": "{}"}},
        ]
    base = {"id": "gen-1", "object": "chat.completion.chunk", "created": 1, "model": "anthropic/claude-opus-5.6"}
    return sse_response(
        [
            {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {
                **base,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if index is None else "tool_calls"}],
            },
        ],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "pictures"), [("anthropic", 13), ("anthropic", 8), ("openrouter", 13)])
async def test_picture_pruning_keeps_the_cache_before_the_first_view(
    tmp_path: Path,
    route: str,
    pictures: int,
) -> None:
    """A drop keeps the cache before the first view, and replay extends the last in-turn request."""
    wire = Wire(
        _picture_reply(route),
        *(_picture_reply(route, i) for i in range(pictures)),
        _picture_reply(route),
        _picture_reply(route),
    )
    if route == "openrouter":
        adapter = openai_family_adapter(
            {"provider": route, "api": "chat_completions", "id": "anthropic/claude-opus-5.6", "api_key": "test-key"},
            tmp_path,
            wire.respond,
        )
    else:
        adapter = route_provider(route, tmp_path, wire)
    provider = pipeline_provider(adapter)
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC",
    )

    def snap() -> ToolValue:
        """View a picture."""
        return ToolValue(
            content="viewed",
            images=[Image(id=VIEWED_IMAGE_ID_PREFIX + "pixel", content=png, mime_type="image/png")],
        )

    agent = spec(provider, toolkit(snap))
    messages = _user("Establish a shared starting point.")
    await run_loop(agent, messages)
    instructions = [{"type": "text", "text": f"View instruction {i}."} for i in range(24)]
    messages.append(Message(role="user", content=instructions))
    await run_loop(agent, messages, hooks=LoopHooks(before_request=(_prune_in_turn_tool_images_hook(provider),)))
    growth_blocks, growth_marks = _message_breakpoints(wire.body(1))
    growth_answer = next(index for index, (role, _) in enumerate(growth_blocks, 1) if role == "assistant")
    assert growth_marks[-2:] == [growth_answer, len(growth_blocks)]
    first_view_boundary = growth_marks[-1]
    assert is_v2_stamp(messages[4].meta.request_identity)
    end = wire.body()
    end_blocks, end_marks = _message_breakpoints(end)
    assert ("viewed image omitted" in json.dumps(end)) is (pictures == 13)
    if pictures == 13:
        assert end_marks[-2] == first_view_boundary
    if route == "anthropic":
        reads = _cached_message_prefixes(wire)
        previous_boundary = _message_breakpoints(wire.body(0))[1][-1]
        assert reads[1] == previous_boundary
        if pictures == 13:
            assert reads[-1] == first_view_boundary

    replayed = project_history_media_for_replay(messages)
    replayed.append(Message(role="user", content="What did you see?"))
    await run_loop(agent, replayed)
    replayed_blocks, _ = _message_breakpoints(wire.body())
    assert replayed_blocks[: len(end_blocks)] == end_blocks


@pytest.mark.asyncio
async def test_a_native_checkpoint_ends_the_search_for_a_cached_request(tmp_path: Path) -> None:
    """An answer whose request the checkpoint consumed cannot move a marker in the new replay."""
    checkpoint = {"type": "compaction", "content": "Summary so far.", "encrypted_content": "opaque"}
    wire = Wire(
        _picture_reply("anthropic"),
        sse_reply([checkpoint, {"type": "text", "text": "Compacted answer."}], usage=_COMPACTION_USAGE),
        _picture_reply("anthropic"),
    )
    adapter = route_provider("anthropic", tmp_path, wire, extra_kwargs={"base_url": "https://openrouter.ai/api"})
    replay = native_settings(adapter, history_generation="cache-checkpoint")
    assert replay is not None
    agent = spec(pipeline_provider(adapter))
    template = replace(EMPTY_REQUEST, native_compaction=replay)
    messages = _user()
    for next_prompt in ("Compact this.", "Continue.", None):
        await run_loop(agent, messages, request_template=template)
        assert is_v2_stamp(messages[-1].meta.request_identity)
        if next_prompt is not None:
            messages.append(Message(role="user", content=next_prompt))
    blocks, marks = _message_breakpoints(wire.body())
    assert blocks[0] == ("assistant", checkpoint)
    assert [blocks[mark - 1][1]["text"] for mark in marks] == ["Compacted answer.", "Continue."]


@pytest.mark.asyncio
async def test_a_claude_fallback_leaves_the_primary_routes_cache_boundary_behind(tmp_path: Path) -> None:
    """The primary's matching answer moves its own marker; the fallback keeps its usual rungs and no stamp."""
    denied = httpx.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "Denied"}})
    primary_wire = Wire(_picture_reply("anthropic"), _picture_reply("anthropic"), denied)
    fallback_wire = Wire(_picture_reply("anthropic"))
    primary = pipeline_provider(route_provider("anthropic", tmp_path, primary_wire))
    fallback = pipeline_provider(route_provider("bedrock_claude", tmp_path, fallback_wire))
    provider = WrappedProvider(
        primary,
        partial(
            fallback_stream,
            model_name="cache-primary",
            cooldown_key="cache-primary",
            chain=(ChainModel("cache-fallback", None, lambda: fallback, "cache-fallback"),),
        ),
    )
    messages = _user("First request.")
    agent = spec(provider)
    expected = request_prefixes(provider, replace(EMPTY_REQUEST, messages=tuple(messages)))[-1]
    await run_loop(agent, messages)
    assert is_v2_stamp(expected)
    assert messages[-1].meta.request_identity == expected
    messages.append(Message(role="user", content="Middle request."))
    await run_loop(agent, messages)
    assert is_v2_stamp(messages[-1].meta.request_identity)

    messages[-2] = replace(messages[-2], content="Edited middle request.")
    messages.append(Message(role="user", content="Follow-up."))
    await run_loop(agent, messages)
    assert _message_breakpoints(primary_wire.body())[1] == [2, 5]
    assert _message_breakpoints(fallback_wire.body())[1] == [4, 5]
    assert messages[-1].meta.attempt_rewritten
    assert messages[-1].meta.request_identity is None


@pytest.mark.asyncio
async def test_a_url_picture_keeps_the_previous_cache_rung_across_parallel_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer without a request identity must not displace the rung its URL picture cached."""
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC",
    )
    download = AsyncMock(return_value=(png, "image/png"))
    monkeypatch.setattr(remote_media, "_download", download)
    wire = Wire(
        _picture_reply("anthropic"),
        sse_reply(
            [{"type": "tool_use", "id": f"toolu_{i}", "name": "inspect_tile", "input": {"tile": i}} for i in range(11)],
            stop_reason="tool_use",
        ),
        _picture_reply("anthropic"),
    )

    def inspect_tile(tile: int) -> str:
        """Inspect one tile of the picture."""
        return f"Tile {tile} inspected."

    agent = spec(pipeline_provider(route_provider("anthropic", tmp_path, wire)), toolkit(inspect_tile))
    messages = _user()
    await run_loop(agent, messages)
    assert is_v2_stamp(messages[-1].meta.request_identity)
    picture = Image(url="https://media.example.test/p.png")
    messages.append(Message(role="user", content="Inspect this.", images=[picture]))
    await run_loop(agent, messages)

    assert download.await_count == 2
    tool_answer = next(message for message in messages if message.tool_calls)
    assert tool_answer.meta.request_identity is None
    previous_blocks, previous_marks = _message_breakpoints(wire.body(1))
    previous_rung = previous_marks[-1]
    assert previous_blocks[previous_rung - 1][1]["type"] == "image"
    assert _message_breakpoints(wire.body(2))[1][-1] - previous_rung > 20
    assert _cached_message_prefixes(wire)[-1] == previous_rung


@pytest.mark.asyncio
async def test_a_nonreplayed_user_picture_leaves_the_answer_before_it_cached(tmp_path: Path) -> None:
    """Cache the newest answer before an attached picture changes the replay on the next turn."""
    wire = Wire(_picture_reply("anthropic"))
    agent = spec(pipeline_provider(route_provider("anthropic", tmp_path, wire)))
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC",
    )
    messages = _user("First request.")
    await run_loop(agent, messages)
    picture = Image(content=png, mime_type="image/png")
    messages.append(Message(role="user", content="Look at this picture.", images=[picture]))
    await run_loop(agent, messages)
    assert is_v2_stamp(messages[-1].meta.request_identity)

    replayed = project_history_media_for_replay(messages)
    instructions = [{"type": "text", "text": f"Follow-up instruction {i}."} for i in range(18)]
    await run_loop(agent, [*replayed, Message(role="user", content=instructions)])

    pictured, marks = _message_breakpoints(wire.body(1))
    following, _ = _message_breakpoints(wire.body(2))
    assert pictured[-1][1]["type"] == "image"
    assert not any(block["type"] == "image" for _, block in following)
    answer_rung = 2
    assert pictured[answer_rung - 1] == ("assistant", {"type": "text", "text": "Done."})
    assert len(following) - answer_rung == 20
    assert _cached_message_prefixes(wire)[-1] == answer_rung
    assert marks == [answer_rung, len(pictured)]
