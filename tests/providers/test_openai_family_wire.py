"""OpenAI-family adapter behavior the wire goldens do not reach: legacy history, errors, overrides, routing."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import base64
import http.client
import importlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from functools import partial
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import httpx
import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import ResponseOutputItem, ResponseToolSearchOutputItem
from pydantic import BaseModel
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import LoopHooks
from mindroom.agent_loop.output_limit import OutputLimitPolicy
from mindroom.budgets.pricing import model_prices
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig, ModelPricing
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_shared_credentials_manager
from mindroom.error_handling import describe_reply_error
from mindroom.history.request_size import RequestSizer
from mindroom.history.summary_call import generate_compaction_summary
from mindroom.hooks.enrichment import continuation_notice_message, runtime_enrichment_message
from mindroom.llm.errors import (
    MALFORMED_TOOL_CALL,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelOutputLimitError,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ToolFreeRequestUnsupported,
    WarmCacheUnavailableError,
)
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import COMPACTION_STATUS_KEY, CONTEXT_GAUGE_KEY, MEDIA_FOLLOW_UP_TEXT, Message
from mindroom.llm.prompt_cache import (
    ELASTIC_PROMPT_CACHE,
    EXTENDED_PROMPT_CACHE,
    FIXED_24H_PROMPT_CACHE,
    PromptCachePolicy,
    PromptCacheStatus,
    assess_request_prompt_cache,
)
from mindroom.llm.provider import (
    DeferredTools,
    ModelRequest,
    NativeCompactionReplay,
    ProviderCallSink,
    ReasoningDelta,
    ReasoningReset,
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
from mindroom.llm.request_identity import is_v2_stamp, request_prefixes, v2_digest, wire_context_key
from mindroom.llm.runs import RunRecord
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.model_defaults import AZURE_OPENAI_API_VERSION_DEFAULT, CODEX_BASE_URL
from mindroom.native_compaction import AFTER_CHECKPOINT_KEY, checkpoint_items, native_compaction_route
from mindroom.prompts import INLINE_MEDIA_FALLBACK_PROMPT
from mindroom.providers.openai import build as openai_build
from mindroom.providers.openai import responses_wire
from mindroom.providers.openai.build import ProviderRuntime, accepted_extra_kwargs, build_provider
from mindroom.providers.openai.chat import ChatAdapter
from mindroom.providers.openai.chat_wire import _CHAT_CHUNK_FIELDS, ChatStream, ChatWire, is_empty_keepalive_chunk
from mindroom.providers.openai.codex_auth import borrow_codex_key
from mindroom.providers.openai.errors import provider_error
from mindroom.providers.openai.response_replay import RESPONSE_OUTPUT_KEY
from mindroom.providers.openai.responses import ResponsesAdapter
from mindroom.providers.openai.responses_wire import ResponsesStream, _replay_item, is_heartbeat_event, usage_report
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.guidance_retry import _MALFORMED_FUNCTION_CALL_GUIDANCE
from mindroom.providers.pipeline.media import _ANSWERED_AUDIO_MARKER, _FALLBACK_MARKER
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy
from mindroom.providers.registry import check_extra_kwargs, configured_model
from mindroom.redaction import redact_sensitive_data
from mindroom.token_counting.counts import count
from mindroom.usage.settlement import price_provider_calls
from mindroom.usage.turn import project_turn_usage
from tests.agent_loop.helpers import run_loop, spec
from tests.history_helpers import stamp_request_identity
from tests.providers.bare_adapter import completed, drain, patch_turn_clock
from tests.providers.golden_support import (
    PacedBytes,
    Wire,
    encoded_response,
    hide_provider_environment,
    httpx2_transport,
    pipeline_provider,
)
from tests.providers.openai_family_support import (
    golden_provider,
    openai_family_adapter,
    provider_runtime,
    unsigned_jwt,
    write_cli_logins,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.usage import ProviderCall

_USAGE = {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54}
_RESPONSE_USAGE = {"input_tokens": 42, "output_tokens": 12, "total_tokens": 54}
_OPENAI_CHAT = {"provider": "openai", "api": "chat_completions", "id": "gpt-6-astra", "api_key": "test-key"}
_OPENAI_RESPONSES = {"provider": "openai", "api": "responses", "id": "gpt-6-astra", "api_key": "test-key"}
_ASTRA_RESPONSES = {**_OPENAI_RESPONSES, "id": "gpt-6.3-astra"}
_CALL_ID = "call_1"
_CALL = {"id": _CALL_ID, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
# A new id a Chat turn stores a call under: when its server sent none, or one outside the id rule Chat requests keep.
_NEW_CHAT_ID = r"call_[0-9a-f]{32}"


def _chunk(delta: dict[str, Any] | None = None, *, finish_reason: str | None = None, **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    choices = [] if delta is None else [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    return {
        "data": {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": choices,
            **extra,
        },
    }


def _chat_reply(*chunks: dict[str, Any], status: int = 200) -> dict[str, Any]:
    events = [*chunks, _chunk(usage=_USAGE), {"data": "[DONE]"}]
    return {"status": status, "headers": {"content-type": "text/event-stream"}, "sse": events}


def _json_reply(body: dict[str, Any], status: int = 200) -> dict[str, Any]:
    return {"status": status, "headers": {"content-type": "application/json"}, "json": body}


def _response(status: str = "completed", output: list[dict[str, Any]] | None = None, **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "model": "gpt-6-astra",
        "status": status,
        "output": output or [],
        "usage": _RESPONSE_USAGE,
        **extra,
    }


def _responses_reply(*events: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": 200,
        "headers": {"content-type": "text/event-stream"},
        "sse": [{"event": event["type"], "data": event} for event in events],
    }


def _text_events(text: str) -> list[dict[str, Any]]:
    return [
        {"type": "response.created", "sequence_number": 0, "response": _response("in_progress", usage=None)},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "msg_1",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
            "logprobs": [],
        },
    ]


def _completed(output: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"type": "response.completed", "sequence_number": 9, "response": _response(output=output)}


class _Built:
    def __init__(
        self,
        tmp_path: Path,
        model_config: dict[str, Any],
        reply: dict[str, Any],
        *,
        idle_timeout_seconds: float | None = None,
    ) -> None:
        built = golden_provider(
            {"input": {"model_config": model_config}, "response_raw": reply},
            tmp_path,
            idle_timeout_seconds=idle_timeout_seconds,
        )
        self.provider: ModelProvider = built.provider
        self.adapter: ModelProvider = built.adapter
        self.requests = built.requests

    def body(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


def _user(text: str = "What should I pack?") -> Message:
    return Message(role="user", content=text)


async def _turn(built: _Built, request: ModelRequest) -> Any:  # noqa: ANN401
    return await complete(built.provider, request)


async def _adapter_turn(built: _Built, request: ModelRequest) -> Any:  # noqa: ANN401
    """Send the request to the bare adapter, past the pipeline's retries."""
    return await complete(built.adapter, request)


# --- Chat parsing ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chat_tool_call_ready_after_trailing_usage_does_not_extend_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_turn_clock(monkeypatch, 0, 7, 8, 9)
    reply = _chat_reply(
        _chunk({"content": "Checking.", "tool_calls": [{**_CALL, "index": 0}]}, finish_reason="tool_calls"),
    )
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    turn = await complete(built.adapter, ModelRequest(messages=[_user()]))

    assert (turn.content, turn.tool_calls, turn.usage.tokens.output_tokens) == ("Checking.", [_CALL], 12)
    assert (turn.usage.decode_duration, turn.usage.decode_output_tokens) == (None, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning_tokens", "encrypted"),
    [(1000, False), (None, False), (None, True)],
    ids=["counted-summary", "unknown-summary", "encrypted-only"],
)
async def test_openrouter_only_times_visible_text_with_counted_reasoning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reasoning_tokens: int | None,
    *,
    encrypted: bool,
) -> None:
    patch_turn_clock(monkeypatch, 0, 8, 8.25, 8.5, 9)
    details = [{"type": "reasoning.encrypted", "data": "c2VhbGVk", "index": 0}]
    reply = _chat_reply(
        _chunk({"reasoning_details": details} if encrypted else {"reasoning": "A summary."}),
        _chunk({"content": "Pack "}),
        _chunk({"content": "light."}, finish_reason="stop"),
    )
    usage = {**_USAGE, "completion_tokens": 1020, "total_tokens": 1062}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    reply["sse"][-2] = _chunk(usage=usage)
    config = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "test-key"}

    turn = await complete(_Built(tmp_path, config, reply).adapter, ModelRequest(messages=[_user()]))

    assert turn.message.reasoning_content == (None if encrypted else "A summary.")
    if encrypted:
        assert turn.message.provider_data["reasoning_details"] == details
    assert (turn.usage.decode_duration, turn.usage.decode_output_tokens) == (
        (0.25, 20) if reasoning_tokens is not None else (None, 0)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "server_tool_use", "commits"),
    [
        pytest.param("usage", {"web_search_requests": 1}, True, id="web-search"),
        pytest.param("usage", {"tool_search_requests": 1}, False, id="tool-search"),
        pytest.param("usage", {"tool_search_requests": 1, "web_search_requests": 1}, True, id="mixed"),
        pytest.param("usage", {"web_search_requests": 0, "tool_search_requests": -1}, None, id="non-positive"),
        pytest.param("online-model", None, None, id="online-model"),
        pytest.param("search-options", None, None, id="search-options"),
    ],
)
async def test_chat_omits_decode_for_hosted_search(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    server_tool_use: dict[str, int] | None,
    commits: bool | None,
) -> None:
    patch_turn_clock(monkeypatch, 0, 0.25, 0.5, 1)
    reply = _chat_reply(_chunk({"content": "Pack "}), _chunk({"content": "light."}, finish_reason="stop"))
    config: dict[str, Any] = {"provider": "openrouter", "id": "openai/gpt-6-astra", "api_key": "test-key"}
    if source == "online-model":
        config["id"] += ":online"
    elif source == "search-options":
        config = {**_OPENAI_CHAT, "extra_kwargs": {"request_params": {"web_search_options": {}}}}
    elif server_tool_use is not None:
        reply["sse"][-2] = _chunk(usage={**_USAGE, "server_tool_use": server_tool_use})
    built = _Built(tmp_path, config, reply)

    events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    progress = [event for event in events if isinstance(event, StreamProgress)]
    assert progress == ([StreamProgress(commits=commits, hosted_tool=True)] if commits is not None else [])
    [turn] = [event for event in events if isinstance(event, TurnCompleted)]
    metrics = turn.message.metrics
    assert metrics.tokens.output_tokens == 12
    expected = (0.25, 12) if source == "usage" and commits is None else (None, 0)
    assert (metrics.decode_duration, metrics.decode_output_tokens) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("counter", "retry"), [("web_search_requests", False), ("tool_search_requests", True)])
async def test_chat_empty_output_limit_retries_only_read_only_hosted_work(
    tmp_path: Path,
    counter: str,
    *,
    retry: bool,
) -> None:
    config = {"provider": "openrouter", "id": "openai/gpt-6-astra:online", "api_key": "test-key"}
    cut_off = _chat_reply(_chunk({"reasoning": "Consider the weather."}, finish_reason="length"))
    cut_off["sse"][-2] = _chunk(usage={**_USAGE, "server_tool_use": {counter: 1}})
    recovery = _chat_reply(_chunk({"content": "Pack a raincoat."}, finish_reason="stop"))
    wire = Wire(encoded_response(cut_off), encoded_response(recovery if retry else cut_off))
    agent = spec(openai_family_adapter(config, tmp_path, wire.respond))
    hooks = LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output)

    if retry:
        _, record = await run_loop(agent, [_user()], hooks=hooks)
        assert record.content == "Pack a raincoat."
    else:
        with pytest.raises(ModelOutputLimitError, match="output token limit while reasoning"):
            await run_loop(agent, [_user()], hooks=hooks)

    assert len(wire.requests) == (2 if retry else 1)


_GROQ_EXECUTED_TOOLS = [{"index": 0, "type": "search", "output": "Rain tomorrow."}]


def test_groq_compound_executed_tools_mark_hosted_work() -> None:
    stream = ChatStream(ChatWire(route="groq", system_role="system"))
    payload = _chunk(
        {"executed_tools": _GROQ_EXECUTED_TOOLS},
        finish_reason="length",
        x_groq={"usage": {**_USAGE, "server_tool_use": {"tool_search_requests": 1}}},
    )

    events = stream.add(payload["data"])

    assert [event for event in events if isinstance(event, StreamProgress)] == [
        StreamProgress(commits=True, hosted_tool=True),
    ]


@pytest.mark.asyncio
async def test_groq_compound_does_not_repeat_hosted_work_after_an_empty_output_limit(tmp_path: Path) -> None:
    config = {"provider": "groq", "id": "groq/compound", "api_key": "test-key"}
    cut_off = _chat_reply(_chunk({"executed_tools": _GROQ_EXECUTED_TOOLS}, finish_reason="length"))
    recovery = _chat_reply(_chunk({"content": "Pack a raincoat."}, finish_reason="stop"))
    wire = Wire(encoded_response(cut_off), encoded_response(recovery))
    agent = spec(openai_family_adapter(config, tmp_path, wire.respond))

    with pytest.raises(ModelOutputLimitError):
        await run_loop(agent, [_user()], hooks=LoopHooks(retry_empty_output=OutputLimitPolicy().retry_empty_output))

    assert len(wire.requests) == 1


@pytest.mark.asyncio
async def test_usage_on_several_chat_chunks_adds_up(tmp_path: Path) -> None:
    """Each chunk's usage adds to the turn's, so every partial report and the final one hold the running sum.

    Every usage-bearing chunk adds to the assistant message's metrics, so a server that repeats its cumulative
    usage on each chunk is counted once per chunk.
    """
    first = {"prompt_tokens": 40, "completion_tokens": 1, "total_tokens": 41}
    reply = _chat_reply(_chunk({"content": "ok"}, usage=first), _chunk({}, finish_reason="stop"))
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    reports = [event for event in events if isinstance(event, UsageReported)]
    assert [
        (report.usage.tokens.input_tokens, report.usage.tokens.output_tokens, report.final) for report in reports
    ] == [
        (40, 1, False),
        (82, 13, False),
        (82, 13, True),
    ]


@pytest.mark.parametrize(
    ("model_config", "reply", "sdk_module", "history"),
    [
        (
            _OPENAI_CHAT,
            _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
            "openai.resources.chat.completions.completions",
            "messages",
        ),
        (
            _OPENAI_RESPONSES,
            _responses_reply(*_text_events("ok"), _completed()),
            "openai.resources.responses.responses",
            "input",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_sdk_sends_the_history_and_tools_without_walking_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_config: dict[str, Any],
    reply: dict[str, Any],
    sdk_module: str,
    history: str,
) -> None:
    """The SDK's walk of typed body fields, which blocks the event loop, never sees the history or the tools."""
    module = importlib.import_module(sdk_module)
    transform = module.async_maybe_transform
    walked: list[dict[str, Any]] = []

    async def recording(data: dict[str, Any], expected_type: object) -> object:
        walked.append(data)
        return await transform(data, expected_type)

    monkeypatch.setattr(module, "async_maybe_transform", recording)
    built = _Built(tmp_path, model_config, reply)
    tool = ToolSpec(name="lookup", description="Look it up.", parameters={"type": "object"}, strict=None)

    await _adapter_turn(built, ModelRequest(messages=[_user()], tools=(tool,)))

    assert len(walked) == 1
    assert not walked[0].get(history)
    assert not walked[0].get("tools")
    body = built.body()
    assert body[history]
    assert body["tools"]
    assert body["stream"] is True


@pytest.mark.parametrize(
    ("model_config", "reply"),
    [
        (_OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop"))),
        (_OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed())),
    ],
)
@pytest.mark.asyncio
async def test_the_history_is_encoded_off_the_event_loop_one_message_at_a_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_config: dict[str, Any],
    reply: dict[str, Any],
) -> None:
    """No JSON encoding of the history runs on the event loop, and each message encodes in its own call.

    The encoder holds the GIL through one call, so a worker thread encoding the whole history at once could still
    stall the loop for most of that call; between calls the loop takes the GIL back.
    """
    loop_thread = threading.current_thread()
    dumps = json.dumps
    encoded: list[tuple[bool, str]] = []

    def recording(obj: object, **kwargs: Any) -> str:  # noqa: ANN401
        text = dumps(obj, **kwargs)
        encoded.append((threading.current_thread() is loop_thread, text))
        return text

    monkeypatch.setattr(json, "dumps", recording)
    built = _Built(tmp_path, model_config, reply)

    await _adapter_turn(
        built,
        ModelRequest(messages=[_user("first marker"), Message(role="assistant", content="second marker")]),
    )

    history = [(on_loop, text) for on_loop, text in encoded if "marker" in text]
    assert history
    assert not [text for on_loop, text in history if on_loop]
    assert not [text for _, text in history if "first marker" in text and "second marker" in text]
    # The SDK's encoder writes no space after a key, which tells its pieces from the digest's.
    body = [text for _, text in history if '": "' not in text]
    assert [text for text in body if "first marker" in text]
    assert [text for text in body if "second marker" in text]
    sent = built.requests[0].content.decode()
    assert "first marker" in sent
    assert "second marker" in sent


@pytest.mark.asyncio
async def test_chat_stream_tolerates_sparse_tool_call_indexes(tmp_path: Path) -> None:
    delta = {
        "tool_calls": [
            {
                "index": 1,
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": '},
            },
        ],
    }
    more = {"tool_calls": [{"index": 1, "function": {"arguments": '"Paris"}'}}]}
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply(_chunk(delta), _chunk(more, finish_reason="tool_calls")))

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    assert turn.tool_calls == [_CALL]
    assert turn.stop_reason == "tool_use"


@pytest.mark.asyncio
@pytest.mark.parametrize(("first_index", "second_index"), [(0.0, 1.0), ("0", "1")], ids=["floats", "strings"])
async def test_chat_stream_keeps_coerced_tool_call_indexes_separate(
    tmp_path: Path,
    first_index: float | str,
    second_index: float | str,
) -> None:
    second = {"id": "call_2", "type": "function", "function": {"name": "get_time", "arguments": '{"city": "Rome"}'}}
    reply = _chat_reply(
        _chunk({"tool_calls": [{**_CALL, "index": first_index}]}),
        _chunk({"tool_calls": [{**second, "index": second_index}]}, finish_reason="tool_calls"),
    )
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    turn = await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert turn.tool_calls == [_CALL, second]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fallback",
    [{}, {"index": False}, {"index": 0.5}, {"index": "invalid"}],
    ids=["missing", "boolean", "fractional", "invalid-string"],
)
async def test_chat_stream_places_calls_by_explicit_index_or_position(tmp_path: Path, fallback: dict[str, Any]) -> None:
    """An explicit zero wins over position; a missing or invalid index uses its position after a malformed entry."""
    calls = [
        {"id": f"call_{city}", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": '}}
        for city in ("paris", "rome")
    ]
    more = {
        "tool_calls": [
            None,
            {**fallback, "function": {"arguments": '"Rome"}'}},
            {"index": 0, "function": {"arguments": '"Paris"}'}},
        ],
    }
    reply = _chat_reply(_chunk({"tool_calls": calls}), _chunk(more, finish_reason="tool_calls"))
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    events = await drain(built.provider, ModelRequest(messages=[_user()]))

    assert [event for event in events if isinstance(event, StreamProgress)] == [
        StreamProgress(produced_work=True, tool_args='{"city": ', tool_call_key=0),
        StreamProgress(produced_work=True, tool_args='{"city": ', tool_call_key=1),
        StreamProgress(produced_work=True, tool_args='"Rome"}', tool_call_key=1),
        StreamProgress(produced_work=True, tool_args='"Paris"}', tool_call_key=0),
    ]
    tool_calls = completed(events).message.tool_calls
    assert tool_calls is not None
    assert [(call["id"], call["function"]["arguments"]) for call in tool_calls] == [
        ("call_paris", '{"city": "Paris"}'),
        ("call_rome", '{"city": "Rome"}'),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("finish_reason", "stop"), [("length", "output_limit"), ("content_filter", "content_filter")])
async def test_chat_finish_reason_maps_to_stop_reason(tmp_path: Path, finish_reason: str, stop: str) -> None:
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply(_chunk({"content": "cut"}, finish_reason=finish_reason)))

    turn = await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert turn.stop_reason == stop
    assert "finish_reason" not in (turn.message.provider_data or {})


def _openrouter_choice_chunk(
    delta: dict[str, Any],
    *,
    finish_reason: str | None = None,
    native_finish_reason: str | None = None,
) -> dict[str, Any]:
    choice: dict[str, Any] = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    if native_finish_reason is not None:
        choice["native_finish_reason"] = native_finish_reason
    return {
        "data": {
            "id": "gen-or-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "google/gemini-4-neon",
            "choices": [choice],
        },
    }


@pytest.mark.parametrize(
    ("payload", "keepalive"),
    [
        (_chunk(), True),
        (_chunk({}), True),
        (_chunk({"role": "assistant", "content": ""}), True),
        (_chunk({"content": "Pack a coat."}), False),
        (_chunk({"refusal": "Cannot comply"}), False),
        (_chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}), False),
        (_chunk({"function_call": {"name": "lookup"}}), False),
        (_chunk({"function_call": {"name": "", "arguments": ""}}), True),
        (_chunk({"reasoning": "Plan."}), False),
        (_chunk({"reasoning_content": ""}), True),
        (_chunk({"reasoning_details": [{"type": "reasoning.text", "text": "Plan."}]}), False),
        (_chunk(choices=[{"index": 0, "delta": {}}, {"index": 1, "delta": {"content": "Plan."}}]), False),
        (_chunk({"executed_tools": _GROQ_EXECUTED_TOOLS}), False),
        (_chunk(x_groq={"usage": _USAGE}), False),
        (_chunk(usage=_USAGE), False),
        (_chunk(usage={}), False),
        (_chunk(x_groq={"usage": {}}), False),
        (_chunk(usage=[]), True),
        (_chunk({}, finish_reason="stop"), False),
        (_openrouter_choice_chunk({}, native_finish_reason="RECITATION"), False),
    ],
)
def test_only_empty_chat_chunks_are_keepalives(payload: dict[str, Any], keepalive: bool) -> None:
    """A choice's progress, usage, and finish reasons make otherwise empty chunks semantic."""
    assert is_empty_keepalive_chunk(payload["data"]) is keepalive


@pytest.mark.parametrize(
    "chunk",
    [None, "proxy", [], {"choices": {}}, {"choices": [None]}, _chunk({"tool_calls": {"bad": "shape"}})["data"]],
)
def test_chat_malformed_frames_are_ignored(chunk: Any) -> None:  # noqa: ANN401
    stream = ChatStream(ChatWire(route="openai", system_role="system"))

    assert stream.add(chunk) == []
    assert is_empty_keepalive_chunk(chunk)


@pytest.mark.parametrize(("route", "report"), [("openai", {"usage": {}}), ("groq", {"x_groq": {"usage": {}}})])
def test_chat_empty_usage_is_a_zero_report(route: str, report: dict[str, Any]) -> None:
    stream = ChatStream(ChatWire(route=route, system_role="system"))

    assert stream.add(report) == [UsageReported(MessageMetrics(tokens=TokenCounts()), final=False)]


@pytest.mark.parametrize("route", ["openai", "groq"])
def test_chat_usage_normalizes_wire_integers(route: str) -> None:
    stream = ChatStream(ChatWire(route=route, system_role="system"))
    usage = {
        "prompt_tokens": "12",
        "completion_tokens": 3.0,
        "total_tokens": "15",
        "prompt_tokens_details": {"cached_tokens": 8.0, "cache_write_tokens": "1", "audio_tokens": "2"},
        "completion_tokens_details": {"reasoning_tokens": "1", "audio_tokens": 2.0},
    }
    chunk = {"x_groq": {"usage": usage}} if route == "groq" else {"usage": usage}

    [report] = stream.add(chunk)

    counts = TokenCounts(
        input_tokens=12,
        output_tokens=3,
        total_tokens=15,
        cache_read_tokens=8,
        cache_write_tokens=1,
        reasoning_tokens=1,
        audio_input_tokens=2,
        audio_output_tokens=2,
        audio_total_tokens=4,
    )
    assert isinstance(report, UsageReported)
    assert report == UsageReported(MessageMetrics(tokens=counts), final=False)
    assert all(type(count) is int for count in report.usage.tokens.to_dict().values())


def test_chat_metadata_excludes_declared_sdk_fields() -> None:
    stream = ChatStream(ChatWire(route="openrouter", system_role="system"))
    chunk = _chunk({"content": "Hi"}, moderation={}, obfuscation="pad", provider="upstream", x_groq={})["data"]

    stream.add(chunk)

    assert frozenset(ChatCompletionChunk.model_fields) == _CHAT_CHUNK_FIELDS
    assert stream.parts.provider_data == {"id": "chatcmpl-1", "model_extra": {"provider": "upstream", "x_groq": {}}}


@pytest.mark.asyncio
async def test_chat_stream_skips_null_choices_keepalive(tmp_path: Path) -> None:
    reply = _chat_reply(_chunk(choices=None), _chunk({"content": "Pack a coat."}, finish_reason="stop"))
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    assert (turn.content, turn.stop_reason) == ("Pack a coat.", "end")
    assert len(built.requests) == 1


@pytest.mark.parametrize("refusal", [{}, {"refusal": "I can't provide that."}], ids=["reasoning-only", "refusal-delta"])
@pytest.mark.asyncio
async def test_openrouter_recitation_finish_reason_maps_to_content_filter_and_logs(
    tmp_path: Path,
    refusal: dict[str, str],
) -> None:
    """OpenRouter RECITATION stays a content filter even when the stream contains a refusal delta."""
    reply = _streamed_chat(
        _openrouter_choice_chunk({"reasoning": "Thinking...", **refusal}),
        _openrouter_choice_chunk({}, finish_reason="error", native_finish_reason="RECITATION"),
        _DONE,
    )
    model_cfg = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    built = _Built(adapter_dir, model_cfg, reply)
    with capture_logs() as adapter_logs:
        events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.stop_reason, completed.raw_stop_reason) == ("content_filter", "RECITATION")
    assert completed.message.reasoning_content == "Thinking..."
    assert completed.message.content is None
    assert "finish_reason" not in (completed.message.provider_data or {})
    assert "native_finish_reason" not in (completed.message.provider_data or {})
    assert any(
        entry["event"] == "chat_abnormal_finish"
        and entry["finish_reason"] == "error"
        and entry["native_finish_reason"] == "RECITATION"
        and entry["stop_reason"] == "content_filter"
        for entry in adapter_logs
    )

    wrapped_dir = tmp_path / "wrapped"
    wrapped_dir.mkdir()
    wrapped = _Built(wrapped_dir, model_cfg, reply)
    with capture_logs() as pipe_logs, pytest.raises(ModelSafeguardRefusal) as raised:
        await _turn(wrapped, ModelRequest(messages=[_user()]))

    assert raised.value.provider_code == "RECITATION"
    assert "RECITATION" in str(raised.value)
    assert len(wrapped.requests) == 1
    [usage_line] = [entry for entry in pipe_logs if entry["event"] == "LLM usage"]
    assert (usage_line["stop_reason"], usage_line["raw_stop_reason"]) == ("content_filter", "RECITATION")


@pytest.mark.asyncio
async def test_openrouter_malformed_function_call_triggers_guidance_retry_before_commit(tmp_path: Path) -> None:
    """OpenRouter MALFORMED_FUNCTION_CALL raises MALFORMED_TOOL_CALL and retries with guidance when uncommitted."""
    model_cfg = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}
    malformed = _streamed_chat(
        _openrouter_choice_chunk({}, finish_reason="error", native_finish_reason="MALFORMED_FUNCTION_CALL"),
        _DONE,
    )
    ok = _chat_reply(_chunk({"content": "Fixed."}, finish_reason="stop"))

    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    built = _Built(adapter_dir, model_cfg, malformed)
    with pytest.raises(ProviderError) as raised:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))
    assert (raised.value.code, raised.value.provider_code) == (MALFORMED_TOOL_CALL, "MALFORMED_FUNCTION_CALL")

    sent: list[httpx2.Request] = []
    replies = iter([malformed, ok])

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(next(replies))

    pipe_dir = tmp_path / "pipe"
    pipe_dir.mkdir()
    provider = pipeline_provider(openai_family_adapter(model_cfg, pipe_dir, respond))
    turn = await complete(provider, ModelRequest(messages=[_user()]))

    assert turn.content == "Fixed."
    assert len(sent) == 2
    second_messages = json.loads(sent[1].content)["messages"]
    assert second_messages[-1]["content"] == _MALFORMED_FUNCTION_CALL_GUIDANCE


@pytest.mark.asyncio
async def test_openrouter_generic_error_finish_reason_retries_uncommitted_and_fails_when_committed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generic finish_reason='error' raises ProviderUnavailable: retries uncommitted, fails immediately after delta."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    model_cfg = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}
    uncommitted_error = _streamed_chat(_openrouter_choice_chunk({}, finish_reason="error"), _DONE)
    ok = _chat_reply(_chunk({"content": "Recovered."}, finish_reason="stop"))

    sent: list[httpx2.Request] = []
    replies = iter([uncommitted_error, ok])

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(next(replies))

    retry_dir = tmp_path / "retry"
    retry_dir.mkdir()
    provider = pipeline_provider(openai_family_adapter(model_cfg, retry_dir, respond))
    turn = await complete(provider, ModelRequest(messages=[_user()]))
    assert (turn.content, len(sent)) == ("Recovered.", 2)

    committed_error = _streamed_chat(
        _openrouter_choice_chunk({"reasoning": "Started thinking..."}),
        _openrouter_choice_chunk({}, finish_reason="error"),
        _DONE,
    )
    committed_dir = tmp_path / "committed"
    committed_dir.mkdir()
    committed = _Built(committed_dir, model_cfg, committed_error)
    attempts: list[ProviderCall] = []
    request = ModelRequest(messages=[_user()], provider_call_sink=ProviderCallSink(record=attempts.append))
    with pytest.raises(ProviderUnavailable) as raised:
        await _turn(committed, request)
    assert raised.value.provider_code == "error"
    assert len(committed.requests) == 1
    [call] = attempts
    assert call.outcome == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delta",
    [
        {"content": "<thi"},
        {
            "tool_calls": [
                {"index": 0, "id": "c1", "type": "function", "function": {"name": "search", "arguments": "{"}},
            ],
        },
    ],
    ids=["buffered-thinking", "buffered-tool-arguments"],
)
async def test_chat_failure_after_buffered_output_stays_retryable_and_unmetered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    delta: dict[str, Any],
) -> None:
    """Unmetered model work is not the commitment that blocks retries."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    model = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}
    reply = _streamed_chat(_chunk(delta), _chunk({}, finish_reason="error"), _DONE)
    built = _Built(tmp_path, model, reply)
    attempts: list[ProviderCall] = []
    request = ModelRequest(messages=[_user()], provider_call_sink=ProviderCallSink(record=attempts.append))
    with pytest.raises(ProviderUnavailable):
        await _turn(built, request)

    assert len(built.requests) == len(attempts) == 5
    assert {(call.outcome, call.tokens, call.time_to_first_token_ms, call.cost_unknown) for call in attempts} == {
        ("failed", None, None, True),
    }


@pytest.mark.asyncio
async def test_openrouter_top_level_sse_error_takes_precedence_over_recitation_finish_reason(tmp_path: Path) -> None:
    """A terminal SSE chunk with both top-level error (502) and choice RECITATION fails via SDK ProviderUnavailable."""
    reply = _streamed_chat(
        {
            "data": {
                "id": "gen-or-mixed",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "google/gemini-4-neon",
                "error": {"code": 502, "message": "Provider returned error"},
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "error",
                        "native_finish_reason": "RECITATION",
                    },
                ],
            },
        },
        _DONE,
    )
    model_cfg = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}
    built = _Built(tmp_path, model_cfg, reply)

    with pytest.raises(ProviderUnavailable):
        await _adapter_turn(built, ModelRequest(messages=[_user()]))


@pytest.mark.asyncio
async def test_chat_unknown_finish_reason_without_native_reason_falls_back_to_finish_reason(tmp_path: Path) -> None:
    """An unknown finish_reason without native_finish_reason surfaces as incomplete with raw_stop_reason set."""
    reply = _streamed_chat(_chunk({"content": "Partial"}, finish_reason="eos"), _DONE)
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.stop_reason, completed.raw_stop_reason) == ("incomplete", "eos")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "status", "incomplete_details", "expected_stop", "expected_raw"),
    [
        ("response.completed", "completed", None, "end", None),
        ("response.incomplete", "incomplete", {"reason": "max_output_tokens"}, "output_limit", "max_output_tokens"),
        ("response.incomplete", "incomplete", {"reason": "content_filter"}, "content_filter", "content_filter"),
        ("response.incomplete", "incomplete", None, "incomplete", "incomplete"),
    ],
    ids=["completed", "max-output-tokens", "content-filter", "incomplete-without-details"],
)
async def test_responses_stop_populates_raw_stop_reason_only_when_abnormal(
    tmp_path: Path,
    event_type: str,
    status: str,
    incomplete_details: dict[str, Any] | None,
    expected_stop: str,
    expected_raw: str | None,
) -> None:
    """Abnormal Responses stops carry ``incomplete_details.reason`` (falling back to status); normal stops omit it."""
    ended = {
        "type": event_type,
        "sequence_number": 9,
        "response": _response(status, incomplete_details=incomplete_details),
    }
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*_text_events("Partial"), ended))

    events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.stop_reason, completed.raw_stop_reason) == (expected_stop, expected_raw)


@pytest.mark.parametrize(
    ("delta", "finish_reason", "raw_reason"),
    [({"content": ""}, "content_filter", "content_filter"), ({"refusal": "I can't help."}, "stop", "refusal")],
)
@pytest.mark.asyncio
async def test_chat_safeguard_stop_is_a_refusal(
    tmp_path: Path,
    delta: dict[str, str],
    finish_reason: str,
    raw_reason: str,
) -> None:
    """Content-filter stops and refusal-only deltas are safeguards, not empty answers."""
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply(_chunk(delta, finish_reason=finish_reason)))

    with pytest.raises(ModelSafeguardRefusal) as raised:
        await _turn(built, ModelRequest(messages=[_user()]))

    assert raised.value.provider_code == raw_reason
    assert len(built.requests) == 1


@pytest.mark.asyncio
async def test_openrouter_refusal_delta_preserves_the_native_finish_reason(tmp_path: Path) -> None:
    reply = _streamed_chat(
        _openrouter_choice_chunk({"refusal": "I can't help."}),
        _openrouter_choice_chunk({}, finish_reason="stop", native_finish_reason="stop"),
        _DONE,
    )
    model_cfg = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}
    built = _Built(tmp_path, model_cfg, reply)

    with pytest.raises(ModelSafeguardRefusal) as raised:
        await _turn(built, ModelRequest(messages=[_user()]))

    assert raised.value.provider_code == "stop"


@pytest.mark.parametrize("streamed", [True, False], ids=["refusal-delta", "terminal-content"])
@pytest.mark.asyncio
async def test_responses_refusal_only_completion_is_a_safeguard_refusal(tmp_path: Path, streamed: bool) -> None:
    """A completed response can report a refusal in streamed deltas or only in its final output."""
    item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "I can't help."}],
    }
    delta = {
        "type": "response.refusal.delta",
        "sequence_number": 1,
        "item_id": "msg_1",
        "output_index": 0,
        "content_index": 0,
        "delta": "I can't help.",
    }
    events = [delta, _completed()] if streamed else [_completed([item])]
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*events))

    with pytest.raises(ModelSafeguardRefusal) as raised:
        await _turn(built, ModelRequest(messages=[_user()]))
    assert raised.value.provider_code == "refusal"


@pytest.mark.asyncio
async def test_a_chat_stream_moves_a_leading_think_block_to_reasoning(tmp_path: Path) -> None:
    """A server without a reasoning parser streams a model's reasoning inside ``<think>``; it never shows as text."""
    reply = _chat_reply(
        _chunk({"content": "<thi"}),
        _chunk({"content": "nk>Rain.</th"}),
        _chunk({"content": "ink>\n\nPack"}),
        _chunk({"content": " a coat."}, finish_reason="stop"),
    )
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, reply)

    events = [event async for event in built.provider.stream(ModelRequest(messages=[_user()]))]

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.message.content, completed.message.reasoning_content) == ("Pack a coat.", "Rain.")
    assert "".join(event.text for event in events if isinstance(event, TextDelta)) == "Pack a coat."
    assert "".join(event.text for event in events if isinstance(event, ReasoningDelta)) == "Rain."
    assert "finish_reason" not in (completed.message.provider_data or {})
    assert built.body()["stream"] is True
    assert built.requests[0].headers["authorization"] == "Bearer not-provided"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "content", "expected"),
    [
        ("llama_cpp", "\n<think>Rain.</think>Pack a coat.", ("Pack a coat.", "Rain.")),
        ("llama_cpp", "<think>\n\n</think>Pack a coat.", ("Pack a coat.", None)),
        ("llama_cpp", "Rain.</think>Pack a coat.", ("Rain.</think>Pack a coat.", None)),
        ("llama_cpp", "Pack a coat. <think>Rain.</think>", ("Pack a coat. <think>Rain.</think>", None)),
        ("llama_cpp", "<think>Rain, cut off at </th", (None, "Rain, cut off at </th")),
        ("groq", "<think>Rain.</think>Pack a coat.", ("Pack a coat.", "Rain.")),
        ("cerebras", "<think>Rain.</think>Pack a coat.", ("Pack a coat.", "Rain.")),
    ],
    ids=[
        "leading-whitespace",
        "empty-reasoning-dropped",
        "no-opening-tag-kept",
        "later-tag-kept",
        "unclosed-reasoning",
        "groq",
        "cerebras",
    ],
)
async def test_a_chat_stream_splits_only_a_think_block_that_opens_the_reply(
    tmp_path: Path,
    provider: str,
    content: str,
    expected: tuple[str | None, str | None],
) -> None:
    """Only a reply that opens with ``<think>`` streams reasoning, and a block the reply never closes is all reasoning."""
    reply = _chat_reply(_chunk({"content": content}, finish_reason="stop"))
    built = _Built(tmp_path, {"provider": provider, "id": "qwen", "api_key": "k"}, reply)

    events = [event async for event in built.provider.stream(ModelRequest(messages=[_user()]))]

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.message.content, completed.message.reasoning_content) == expected
    text = "".join(event.text for event in events if isinstance(event, TextDelta))
    reasoning = "".join(event.text for event in events if isinstance(event, ReasoningDelta))
    assert (text or None, reasoning or None) == expected


@pytest.mark.asyncio
async def test_text_a_chat_stream_holds_until_its_end_is_still_its_first_output(tmp_path: Path) -> None:
    """A reply that could still open a ``<think>`` block shows nothing until the stream ends, then times the turn."""
    reply = _chat_reply(_chunk({"content": "<"}, finish_reason="stop"))
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, reply)

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    assert turn.content == "<"
    assert turn.usage.time_to_first_token is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["llama_cpp", "groq", "cerebras"])
@pytest.mark.parametrize(
    ("server_id", "stored"),
    [
        (None, _NEW_CHAT_ID),
        ("functions.get_weather:0", _NEW_CHAT_ID),
        (f"call_{'a' * 35}", f"call_{'a' * 35}"),
        (f"call_{'a' * 36}", _NEW_CHAT_ID),
    ],
    ids=["omitted", "unprefixed", "at-40-characters", "past-40-characters"],
)
async def test_a_chat_call_keeps_only_a_server_id_that_chat_requests_send_unchanged(
    tmp_path: Path,
    provider: str,
    server_id: str | None,
    stored: str,
) -> None:
    """A call without an id or with one outside the Chat rule gets a new id that fits it, on every Chat route.

    Chat requests rewrite an id that is not ``call_`` and at most 40 characters, so the call is stored under one they
    send unchanged.
    """
    built = _Built(tmp_path, {"provider": provider, "id": "qwen", "api_key": "k"}, _tool_call_reply(server_id))

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    assert re.fullmatch(stored, turn.tool_calls[0]["id"])


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["groq", "cerebras"])
async def test_groq_and_cerebras_streams_record_their_reasoning(tmp_path: Path, provider: str) -> None:
    """The reasoning these routes stream in ``reasoning`` reaches the turn, as on every other Chat route."""
    reply = _chat_reply(
        _chunk({"reasoning": "Rain is likely"}),
        _chunk({"reasoning": " this afternoon."}),
        _chunk({"content": "Pack a coat."}, finish_reason="stop"),
    )
    built = _Built(tmp_path, {"provider": provider, "id": "gpt-oss-120b", "api_key": "k"}, reply)

    events = [event async for event in built.provider.stream(ModelRequest(messages=[_user()]))]

    completed = events[-1]
    assert isinstance(completed, TurnCompleted)
    assert (completed.message.content, completed.message.reasoning_content) == (
        "Pack a coat.",
        "Rain is likely this afternoon.",
    )
    assert [event.text for event in events if isinstance(event, ReasoningDelta)] == [
        "Rain is likely",
        " this afternoon.",
    ]


class _Packing(BaseModel):
    item: str


def _answer_call_reply(arguments: str) -> dict[str, Any]:
    """Return a Chat stream whose one call is the forced ``structured_output`` call with ``arguments``."""
    call = {
        "index": 0,
        "id": "call-1",
        "type": "function",
        "function": {"name": "structured_output", "arguments": arguments},
    }
    return _chat_reply(_chunk({"tool_calls": [call]}, finish_reason="tool_calls"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_config",
    [
        {"provider": "groq", "id": "openai/gpt-oss-120b", "api_key": "k"},
        {"provider": "deepseek", "id": "deepseek-flash", "api_key": "k", "extra_kwargs": {"use_thinking": False}},
    ],
    ids=["groq", "deepseek-without-thinking"],
)
async def test_a_route_that_can_force_a_tool_asks_for_structured_output_with_a_forced_call(
    tmp_path: Path,
    model_config: dict[str, Any],
) -> None:
    """The output schema goes as the one tool the request forces, streamed, and the call carries the answer."""
    built = _Built(tmp_path, model_config, _answer_call_reply('{"item": "coat"}'))

    turn = await _turn(built, ModelRequest(messages=[_user()], output_schema=_Packing))

    body = built.body()
    assert built.adapter.capabilities.structured_output == "forced_tool"
    assert "response_format" not in body
    assert body["stream"] is True
    assert body["tool_choice"] == {"type": "function", "function": {"name": "structured_output"}}
    assert [tool["function"]["name"] for tool in body["tools"]] == ["structured_output"]
    assert body["tools"][0]["function"]["parameters"] == _Packing.model_json_schema()
    assert [call["function"]["arguments"] for call in turn.tool_calls] == ['{"item": "coat"}']


@pytest.mark.parametrize(
    ("extra_kwargs", "structured_output"),
    [
        ({"use_thinking": False, "extra_body": {"thinking": {"type": "enabled"}}}, "json_mode"),
        ({"request_params": {"extra_body": {"thinking": {"type": "disabled"}}}}, "forced_tool"),
    ],
    ids=["authored-on", "authored-off"],
)
def test_a_deepseek_route_follows_the_thinking_its_requests_send(
    tmp_path: Path,
    extra_kwargs: dict[str, Any],
    structured_output: str,
) -> None:
    """An authored ``extra_body.thinking`` wins over ``use_thinking`` on the wire, so the structured-output mode follows it."""
    config = {"provider": "deepseek", "id": "deepseek-flash", "api_key": "k", "extra_kwargs": extra_kwargs}
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "{}"}, finish_reason="stop")))

    assert built.adapter.capabilities.structured_output == structured_output


@pytest.mark.asyncio
async def test_a_thinking_deepseek_model_asks_for_structured_output_in_json_mode(tmp_path: Path) -> None:
    """DeepSeek rejects a forced tool call in thinking mode, so a thinking model asks for JSON instead."""
    built = _Built(
        tmp_path,
        {"provider": "deepseek", "id": "deepseek-flash", "api_key": "k"},
        _chat_reply(_chunk({"content": '{"item": "coat"}'}, finish_reason="stop")),
    )

    turn = await _turn(built, ModelRequest(messages=[_user()], output_schema=_Packing))

    body = built.body()
    assert built.adapter.capabilities.structured_output == "json_mode"
    assert (body["response_format"], "tools" in body, "tool_choice" in body) == ({"type": "json_object"}, False, False)
    assert turn.content == '{"item": "coat"}'


def _tool_call_reply(server_id: str | None) -> dict[str, Any]:
    """Return a Chat stream with one ``get_weather`` call under ``server_id``, or no id when it is None."""
    call: dict[str, Any] = {"index": 0, "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    if server_id is not None:
        call["id"] = server_id
    return _chat_reply(_chunk({"tool_calls": [call]}, finish_reason="tool_calls"))


_COAT = _chunk({"content": "Pack a coat."})
_STOP = _chunk({}, finish_reason="stop")
_DONE = {"data": "[DONE]"}


def _chat_events(*chunks: dict[str, Any]) -> dict[str, Any]:
    return {"status": 200, "headers": {"content-type": "text/event-stream"}, "sse": list(chunks)}


def _streamed_chat(*chunks: dict[str, Any]) -> dict[str, Any]:
    """Return a Chat stream whose body streams as a server's does, so the adapter can tell where it ends."""
    return {**_chat_events(*chunks), "pause_seconds": 0.0}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "stop_reason"),
    [([_STOP, _DONE], "end"), ([_STOP], "end"), ([_DONE], None)],
    ids=["finish-reason-and-done", "finish-reason-without-done", "done-without-finish-reason"],
)
async def test_a_chat_stream_ends_its_turn_at_a_finish_reason_or_done(
    tmp_path: Path,
    ending: list[dict[str, Any]],
    stop_reason: str | None,
) -> None:
    """OpenAI-compatible servers may omit ``finish_reason`` or ``[DONE]``; either one ends the turn."""
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, _streamed_chat(_COAT, *ending))

    turn = await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert (turn.content, turn.stop_reason) == ("Pack a coat.", stop_reason)


class _RecordedBody(PacedBytes):
    """A streamed response body that records whether it was closed."""

    closed = False

    async def aclose(self) -> None:
        """Record the close."""
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [[_STOP, _DONE], []], ids=["ended-at-done", "cut-off"])
async def test_a_chat_stream_closes_its_response_body(tmp_path: Path, ending: list[dict[str, Any]]) -> None:
    """The response body is closed once the stream stops, at ``[DONE]`` or cut off, which releases its connection."""
    whole = encoded_response(_chat_events(_COAT, *ending))
    body = _RecordedBody([whole.content])
    adapter = openai_family_adapter(
        {"provider": "llama_cpp", "id": "qwen"},
        tmp_path,
        lambda _request: httpx.Response(200, headers=whole.headers, stream=body),
    )

    [event async for event in adapter.stream(ModelRequest(messages=[_user()]))]

    assert body.closed


@pytest.mark.asyncio
async def test_a_chat_stream_cut_off_without_a_finish_reason_or_done_ends_no_turn(tmp_path: Path) -> None:
    """A body that ends after text without either was cut off: its text arrives, but the turn does not end.

    The request pipeline turns the missing turn into its retryable early-end error.
    """
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, _streamed_chat(_COAT))

    events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    assert events == [TextDelta("Pack a coat.")]


@pytest.mark.asyncio
async def test_a_chat_call_id_may_arrive_after_its_name_and_arguments(tmp_path: Path) -> None:
    opening = {"index": 0, "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    identified = {"index": 0, "id": "call_1", "type": "function"}
    built = _Built(
        tmp_path,
        {"provider": "llama_cpp", "id": "qwen"},
        _chat_reply(
            _chunk({"tool_calls": [opening]}),
            _chunk({"tool_calls": [identified]}, finish_reason="tool_calls"),
        ),
    )

    events = await drain(built.provider, ModelRequest(messages=[_user()]))

    assert [event for event in events if isinstance(event, StreamProgress)] == [
        StreamProgress(produced_work=True, tool_args='{"city": "Paris"}', tool_call_key=0),
        StreamProgress(produced_work=True),
    ]
    assert completed(events).message.tool_calls == [_CALL]


@pytest.mark.asyncio
async def test_an_openrouter_stream_keeps_its_reasoning_details_and_routing_fields(tmp_path: Path) -> None:
    """Reasoning details streamed in pieces are stored whole for replay, with the upstream OpenRouter routed to.

    A text joins its pieces up to the one carrying its signature, as OpenRouter's unstreamed replies hold it; an
    encrypted detail is stored as it came.
    """
    text = {"type": "reasoning.text", "format": "anthropic-claude-v1", "index": 0}
    encrypted = {"type": "reasoning.encrypted", "data": "c2VhbGVk", "format": "anthropic-claude-v1", "index": 1}
    built = _Built(
        tmp_path,
        {"provider": "openrouter", "id": "anthropic/claude-sonnet-5.6", "api_key": "k"},
        _chat_reply(
            _chunk(
                {"reasoning": "Rain is likely", "reasoning_details": [{**text, "text": "Rain is likely"}]},
                provider="Anthropic",
            ),
            _chunk(
                {"reasoning": " this afternoon.", "reasoning_details": [{**text, "text": " this afternoon."}]},
                provider="Anthropic",
            ),
            _chunk({"reasoning_details": [{**text, "signature": "c2lnbmVk"}, encrypted]}, provider="Anthropic"),
            _chunk({"content": "Pack a coat."}, finish_reason="stop", provider="Anthropic"),
        ),
    )

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    assert turn.message.reasoning_content == "Rain is likely this afternoon."
    assert turn.message.provider_data["reasoning_details"] == [
        {**text, "text": "Rain is likely this afternoon.", "signature": "c2lnbmVk"},
        encrypted,
    ]
    assert turn.message.provider_data["model_extra"] == {"provider": "Anthropic"}


@pytest.mark.asyncio
async def test_a_reply_v2026_11_389_stored_sends_its_reasoning_details_whole(tmp_path: Path) -> None:
    """Reasoning details v2026.11.389 stored as their streamed pieces are sent whole, the stored pieces kept.

    Pieces join within one type, index, and id up to a text's signature; encrypted details stay apart.
    """
    claude = {"type": "reasoning.text", "format": "anthropic-claude-v1", "index": 0}
    summary = {"type": "reasoning.summary", "format": "openai-responses-v1", "index": 0}
    sealed = {"type": "reasoning.encrypted", "format": "openai-responses-v1", "index": 1}
    redacted = {"type": "reasoning.encrypted", "format": "anthropic-claude-v1", "index": 0}
    text = {"type": "reasoning.text", "format": "unknown"}
    stored = {
        "Two signed thoughts.": [
            {**claude, "text": "Rain"},
            {**claude, "text": " is likely."},
            {**claude, "signature": "c2lnLTE="},
            {**claude, "text": "Pack"},
            {**claude, "text": " a coat."},
            {**claude, "signature": "c2lnLTI="},
        ],
        "A summary and its sealed reasoning.": [
            {**summary, "summary": "**Rain**"},
            {**summary, "summary": " ahead."},
            {**sealed, "id": "rs_1", "data": "ZW5jLTE="},
            {**sealed, "id": "rs_2", "data": "ZW5jLTI="},
        ],
        "Two redacted thoughts.": [{**redacted, "data": "cmVkLTE="}, {**redacted, "data": "cmVkLTI="}],
        "Summaries of two ids.": [
            {**summary, "id": "rs_1", "summary": "Rain"},
            {**summary, "id": "rs_1", "summary": " ahead."},
            {**summary, "id": "rs_2", "summary": "Sun later."},
        ],
        "Two indexes and types.": [
            {**text, "index": 0, "text": "Rain"},
            {**text, "index": 0, "text": " ahead."},
            {**text, "index": 1, "text": "Sun"},
            {**summary, "index": 1, "summary": "Sun later."},
        ],
    }
    history = [_user()]
    for content, pieces in stored.items():
        reply = Message(role="assistant", content=content, provider_data={"reasoning_details": deepcopy(pieces)})
        history += [reply, _user("And then?")]
    built = _Built(
        tmp_path,
        {"provider": "openrouter", "id": "z-ai/glm-5.3", "api_key": "k"},
        _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
    )

    await _turn(built, ModelRequest(messages=history))

    sent = {message["content"]: message["reasoning_details"] for message in built.body()["messages"][1::2]}
    assert sent == {
        "Two signed thoughts.": [
            {**claude, "text": "Rain is likely.", "signature": "c2lnLTE="},
            {**claude, "text": "Pack a coat.", "signature": "c2lnLTI="},
        ],
        "A summary and its sealed reasoning.": [
            {**summary, "summary": "**Rain** ahead."},
            {**sealed, "id": "rs_1", "data": "ZW5jLTE="},
            {**sealed, "id": "rs_2", "data": "ZW5jLTI="},
        ],
        "Two redacted thoughts.": [{**redacted, "data": "cmVkLTE="}, {**redacted, "data": "cmVkLTI="}],
        "Summaries of two ids.": [
            {**summary, "id": "rs_1", "summary": "Rain ahead."},
            {**summary, "id": "rs_2", "summary": "Sun later."},
        ],
        "Two indexes and types.": [
            {**text, "index": 0, "text": "Rain ahead."},
            {**text, "index": 1, "text": "Sun"},
            {**summary, "index": 1, "summary": "Sun later."},
        ],
    }
    assert [message.provider_data["reasoning_details"] for message in history[1::2]] == list(stored.values())


def test_chat_reasoning_carries_when_its_call_or_last_text_began() -> None:
    """OpenRouter sends a call's reasoning in one burst at its end, so a thought starts at the call or its last text."""
    before = time.monotonic()
    stream = ChatStream(ChatWire(route="openrouter", system_role="system"))
    created = time.monotonic()
    time.sleep(0.01)

    def delta(fields: dict[str, Any]) -> ReasoningDelta:
        [event] = stream.add(_chunk(fields)["data"])
        assert isinstance(event, ReasoningDelta)
        return event

    # OpenRouter's reasoning chunks carry an empty ``content`` beside the reasoning.
    first = delta({"reasoning": "Plan.", "content": ""})
    stream.add(_chunk({"content": "Checking."})["data"])
    text_sent = time.monotonic()
    time.sleep(0.01)
    second = delta({"reasoning": "Next.", "content": ""})

    assert first.started_at is not None
    assert before <= first.started_at <= created
    assert second.started_at is not None
    assert created <= second.started_at <= text_sent


def test_chat_reasoning_streamed_as_written_starts_when_it_arrives() -> None:
    """Routes other than OpenRouter stream reasoning as the model writes it, so a thought starts at its first piece."""
    stream = ChatStream(ChatWire(route="deepseek", system_role="system"))

    [event] = stream.add(_chunk({"reasoning_content": "Plan."})["data"])

    assert event == ReasoningDelta("Plan.")


def test_chat_typed_content_parts_split_into_text_and_reasoning() -> None:
    """Mistral's GLM models stream ``content`` as typed parts; ``thinking`` parts are reasoning, ``text`` parts reply."""
    stream = ChatStream(ChatWire(route="openai", system_role="system"))
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "Plan."}], "closed": True},
        {"type": "text", "text": "pong"},
    ]
    chunk = _chunk({"content": content})["data"]

    events = stream.add(chunk)
    stream.finish()

    assert events == [ReasoningDelta("Plan."), TextDelta("pong")]
    assert stream.parts.content == "pong"
    assert stream.parts.reasoning == "Plan."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_config",
    [
        {"provider": "kimi", "id": "k3", "extra_kwargs": {"kimi_home": "<kimi_home>"}},
        {"provider": "deepseek", "id": "deepseek-flash", "api_key": "k"},
        {"provider": "llama_cpp", "id": "qwen"},
    ],
    ids=["kimi", "deepseek", "llama_cpp"],
)
async def test_an_empty_reasoning_field_is_sent_back_in_the_tool_loop(
    tmp_path: Path,
    model_config: dict[str, Any],
) -> None:
    """A turn that streamed an empty ``reasoning_content`` with its call sends it back, as thinking APIs require."""
    built = _Built(
        tmp_path,
        model_config,
        _chat_reply(_chunk({"reasoning_content": ""}), _chunk({"tool_calls": [_CALL]}, finish_reason="tool_calls")),
    )
    turn = await _turn(built, ModelRequest(messages=[_user()]))
    result = Message(role="tool", content="Rain.", tool_call_id=turn.message.tool_calls[0]["id"])

    await _turn(built, ModelRequest(messages=[_user(), turn.message, result]))

    assert built.body(1)["messages"][1]["reasoning_content"] == ""


@pytest.mark.parametrize(
    ("provider", "override", "replays"),
    [
        ("llama_cpp", {}, True),
        ("llama_cpp", {"replay_reasoning_content": False}, False),
        ("openai", {}, False),
        ("openai", {"replay_reasoning_content": True}, True),
    ],
    ids=["llama-default", "llama-opt-out", "openai-default", "openai-opt-in"],
)
@pytest.mark.parametrize("reasoning", ["Check the forecast.", ""], ids=["text", "empty"])
@pytest.mark.asyncio
async def test_chat_replays_only_assistant_reasoning_when_enabled(
    tmp_path: Path,
    provider: str,
    override: dict[str, bool],
    replays: bool,
    reasoning: str,
) -> None:
    model_config = {
        "provider": provider,
        "id": "qwen",
        "api_key": "test-key",
        "extra_kwargs": {"base_url": "http://localhost:8080/v1", **override},
    }
    built = _Built(tmp_path, model_config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))
    history = [
        Message(role="system", content="Be brief.", reasoning_content="not assistant reasoning"),
        Message(role="user", content="Hello.", reasoning_content="not assistant reasoning"),
        Message(role="assistant", content="Hi!", reasoning_content=reasoning),
        _user(),
        Message(role="assistant", tool_calls=[_CALL], reasoning_content=reasoning),
        Message(role="tool", content="Rain.", tool_call_id=_CALL_ID, reasoning_content="not assistant reasoning"),
        Message(role="assistant", content="Pack a coat."),
        _user("And for the evening?"),
    ]

    await _adapter_turn(built, ModelRequest(messages=history))

    body = built.body()
    assert "replay_reasoning_content" not in body
    replayed = {i: msg["reasoning_content"] for i, msg in enumerate(body["messages"]) if "reasoning_content" in msg}
    assert replayed == ({2: reasoning, 4: reasoning} if replays else {})


@pytest.mark.parametrize("provider", ["llama_cpp", "openai"])
def test_reasoning_content_replay_changes_chat_cache_identity(tmp_path: Path, provider: str) -> None:
    runtime = provider_runtime(resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}))
    extra = {"base_url": "http://localhost:8080/v1"}
    model = ModelConfig(provider=provider, id="qwen", extra_kwargs=extra)
    default = build_provider(model, runtime)
    enabled, disabled = (
        build_provider(model.model_copy(update={"extra_kwargs": {**extra, "replay_reasoning_content": value}}), runtime)
        for value in (True, False)
    )

    request = ModelRequest(messages=[_user()])
    matching = enabled if provider == "llama_cpp" else disabled
    assert default.cache_route_key == matching.cache_route_key
    assert default.context_key(request) == matching.context_key(request)
    assert enabled.cache_route_key != disabled.cache_route_key
    assert enabled.context_key(request) != disabled.context_key(request)


@pytest.mark.parametrize(
    ("provider", "replay", "preserves_key"),
    [
        ("openrouter", None, True),
        ("deepseek", None, True),
        ("kimi", None, True),
        ("azure", None, True),
        ("zai", None, True),
        ("groq", None, True),
        ("cerebras", None, True),
        ("openai", None, True),
        ("openai", False, True),
        ("openai", True, False),
        ("llama_cpp", False, True),
        ("llama_cpp", None, False),
        ("llama_cpp", True, False),
    ],
)
def test_only_new_reasoning_replay_changes_the_old_cache_route_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    replay: bool | None,
    preserves_key: bool,
) -> None:
    """Existing warm conversations retain their persisted cache key unless their replay format changes."""
    hide_provider_environment(monkeypatch)
    runtime = provider_runtime(resolve_runtime_paths(config_path=tmp_path / "config.yaml", process_env={}))
    model = ModelConfig(
        provider=provider,
        api="chat_completions" if provider == "openai" else None,
        id="m",
        api_key="test-key",
        extra_kwargs={"replay_reasoning_content": replay} if replay is not None else None,
    )
    adapter = build_provider(model, runtime)
    identity = adapter.identity
    old_key = v2_digest(
        (
            identity.id,
            identity.provider,
            identity.endpoint,
            provider,
            "developer" if provider == "openai" else "system",
            (None, AZURE_OPENAI_API_VERSION_DEFAULT) if provider == "azure" else None,
            identity.id,
            {},  # headers
            {},  # query
            (None, None),  # cache key and user
            None,  # cache retention
            None,  # cache options
            None,  # upstream provider
            None,  # upstream models
            None,  # upstream route
            None,  # preset
            (True, True) if provider == "openrouter" else None,
        ),
    )

    assert (adapter.cache_route_key == old_key) is preserves_key


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "groq", "cerebras"])
async def test_a_chat_request_sends_no_participant_name_and_no_empty_call_list(tmp_path: Path, provider: str) -> None:
    """A stored message's ``name`` is not sent, and an assistant message with no calls sends no ``tool_calls``."""
    history = [
        Message(role="user", content="Hi", name="alice"),
        Message(role="assistant", content="Hello.", tool_calls=[]),
        _user(),
    ]
    model_config = _OPENAI_CHAT if provider == "openai" else _DECISION_ROUTES[provider][0]
    built = _Built(tmp_path, model_config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=history))

    assert built.body()["messages"][:2] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "env_file", "system_role"),
    [
        (_OPENAI_CHAT, "", "developer"),
        ({**_OPENAI_CHAT, "extra_kwargs": {"base_url": "https://api.openai.com/v1/"}}, "", "developer"),
        ({**_OPENAI_CHAT, "extra_kwargs": {"base_url": "http://localhost:8000/v1"}}, "", "system"),
        ({**_OPENAI_CHAT, "extra_kwargs": {"client_params": {"base_url": "http://vllm.test/v1"}}}, "", "system"),
        (_OPENAI_CHAT, "OPENAI_BASE_URL=http://127.0.0.1:8080/v1\n", "system"),
        (
            {"provider": "llama_cpp", "id": "qwen", "extra_kwargs": {"base_url": "http://localhost:8080/v1"}},
            "",
            "system",
        ),
    ],
    ids=["openai", "openai-endpoint-set", "base-url", "client-params-base-url", "env-base-url", "llama-cpp"],
)
async def test_only_openai_s_own_api_gets_the_system_prompt_as_developer(
    tmp_path: Path,
    model_config: dict[str, Any],
    env_file: str,
    system_role: str,
) -> None:
    """An OpenAI-compatible server behind ``provider: openai``, such as vLLM or llama.cpp, gets the ``system`` role."""
    (tmp_path / ".env").write_text(env_file, encoding="utf-8")
    built = _Built(tmp_path, model_config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[Message(role="system", content="Be brief."), _user()]))

    assert built.body()["messages"][0] == {"role": system_role, "content": "Be brief."}


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "groq", "cerebras"])
async def test_a_chat_request_sends_stored_calls_without_other_routes_fields(tmp_path: Path, provider: str) -> None:
    """A call another route stored keeps only the Chat call fields, without Gemini's or Responses' replay state."""
    gemini_call = {**_CALL, "id": "call_gemini", "thought_signature": "c2ln"}
    responses_call = {**_CALL, "id": "fc_1", "call_id": "call_resp"}
    history = [
        _user(),
        Message(role="assistant", tool_calls=[gemini_call, responses_call]),
        Message(role="tool", tool_call_id="call_gemini", tool_name="get_weather", content="sunny"),
        Message(role="tool", tool_call_id="fc_1", tool_name="get_weather", content="rainy"),
        _user(),
    ]
    model_config = _OPENAI_CHAT if provider == "openai" else _DECISION_ROUTES[provider][0]
    built = _Built(tmp_path, model_config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=history))

    sent = built.body()["messages"][1]["tool_calls"]
    assert [set(call) for call in sent] == [{"id", "type", "function"}] * 2
    assert [call["function"] for call in sent] == [_CALL["function"]] * 2


@pytest.mark.asyncio
async def test_a_thread_switching_to_a_chat_route_rewrites_foreign_call_ids(tmp_path: Path) -> None:
    """Calls a Responses model made earlier in the thread, and their results, take ids Chat Completions accepts."""
    responses_call = {**_CALL, "id": "fc_68a1", "call_id": "call_68a1"}
    chat_call = {**_CALL, "id": "call_2"}
    # A result may name either id of a Responses call, and a resumed turn repeats the call it continues.
    history = [
        _user(),
        Message(role="assistant", tool_calls=[responses_call, chat_call]),
        Message(role="tool", tool_call_id="fc_68a1", content="sunny"),
        Message(role="tool", tool_call_id="call_2", content="rainy"),
        Message(role="assistant", tool_calls=[responses_call]),
        Message(role="tool", tool_call_id="call_68a1", content="sunny"),
    ]
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=history))

    sent = built.body()["messages"]
    rewritten = "call_" + "0" * 35
    assert [call["id"] for call in sent[1]["tool_calls"]] == [rewritten, "call_2"]
    assert [message["tool_call_id"] for message in sent if message["role"] == "tool"] == [
        rewritten,
        "call_2",
        rewritten,
    ]
    assert sent[4]["tool_calls"][0]["id"] == rewritten
    assert history[1].tool_calls == [responses_call, chat_call]


# --- Chat attachments -----------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_chat_route_sends_audio_and_file_attachments_inline(tmp_path: Path) -> None:
    """Chat Completions carries attachments as inline parts after the text, the audio ahead of the file.

    The file part is named by the attachment's original filename, not its stored path.
    """
    voice = tmp_path / "att_voice.wav"
    voice.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt synthetic")
    report = tmp_path / "att_report.pdf"
    report.write_bytes(b"%PDF-1.7 synthetic")
    message = Message(
        role="user",
        content="Summarize both.",
        audio=[Audio(id="att_voice", filepath=str(voice), mime_type="audio/wav")],
        files=[File(id="att_report", filepath=str(report), mime_type="application/pdf", filename="report.pdf")],
    )
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[message]))

    pdf = base64.b64encode(report.read_bytes()).decode()
    assert built.body()["messages"][0]["content"] == [
        {"type": "text", "text": "Summarize both."},
        {
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(voice.read_bytes()).decode(), "format": "wav"},
        },
        {"type": "file", "file": {"filename": "report.pdf", "file_data": f"data:application/pdf;base64,{pdf}"}},
    ]


@pytest.mark.asyncio
async def test_openrouter_chat_sends_voice_audio_only_before_an_assistant_message(tmp_path: Path) -> None:
    """Request 1 carries ``input_audio``; requests 2 and 3 carry a byte-identical text note without audio."""
    voice_path = tmp_path / "att_voice.wav"
    voice_path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt synthetic")
    voice = Message(
        role="user",
        content="🎤 Check the tests.",
        audio=[Audio(id="att_voice", filepath=str(voice_path), mime_type="audio/wav")],
    )
    call_1 = Message(
        role="assistant",
        tool_calls=[{"id": "call_1", "type": "function", "function": {"name": "run", "arguments": "{}"}}],
    )
    tool_1 = Message(role="tool", tool_call_id="call_1", content="ok")
    call_2 = Message(
        role="assistant",
        tool_calls=[{"id": "call_2", "type": "function", "function": {"name": "run", "arguments": "{}"}}],
    )
    tool_2 = Message(role="tool", tool_call_id="call_2", content="ok")
    config = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "test-key"}
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[voice]))
    await _turn(built, ModelRequest(messages=[voice, call_1, tool_1]))
    await _turn(built, ModelRequest(messages=[voice, call_1, tool_1, call_2, tool_2]))

    first, second, third = (built.body(i)["messages"][0] for i in range(3))
    assert any(part.get("type") == "input_audio" for part in first["content"])
    assert isinstance(second["content"], str)
    assert _ANSWERED_AUDIO_MARKER in second["content"]
    assert "audio (att_voice)" in second["content"]
    assert json.dumps(second, sort_keys=True) == json.dumps(third, sort_keys=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["Compare them.", None], ids=["with-text", "without-text"])
async def test_a_chat_route_keeps_file_attachments_in_the_order_they_came(tmp_path: Path, text: str | None) -> None:
    """Each file keeps its place among the message's files, and a message without text still carries them."""
    files = [File(content=f"%PDF-{name}".encode(), filename=f"{name}.pdf") for name in ("first", "second", "third")]
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[Message(role="user", content=text, files=files)]))

    content = built.body()["messages"][0]["content"]
    assert [part["file"]["filename"] for part in content if part["type"] == "file"] == [
        "first.pdf",
        "second.pdf",
        "third.pdf",
    ]
    assert [part["text"] for part in content if part["type"] == "text"] == ([text] if text else [])


@pytest.mark.asyncio
async def test_openrouter_chat_sends_video_parts_with_mime_resolution_and_canonical_order(tmp_path: Path) -> None:
    """OpenRouter Chat sends inline/URL videos with resolved MIME types in canonical media order, omitting empties."""
    mov_path = tmp_path / "clip.mov"
    mov_path.write_bytes(b"mov-bytes")
    bin_path = tmp_path / "clip.bin"
    bin_path.write_bytes(b"bin-bytes")
    empty_path = tmp_path / "empty.mp4"
    empty_path.write_bytes(b"")
    config = {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "test-key"}
    reply = _chat_reply(_chunk({"content": "ok"}, finish_reason="stop"))
    message = Message(
        role="user",
        content="Watch all.",
        images=[Image(content=b"\x89PNG\r\n\x1a\n" + bytes(8), mime_type="image/png")],
        audio=[Audio(content=b"RIFF", format="wav", mime_type="audio/wav")],
        videos=[
            Video(content=b"qt-bytes", mime_type="video/quicktime"),
            Video(content=b"webm-bytes", mime_type="application/octet-stream", format=".WEBM "),
            Video(content=b"custom-bytes", format="x-custom"),
            Video(filepath=str(mov_path)),
            Video(filepath=str(bin_path)),
            Video(content=b""),
            Video(filepath=str(empty_path)),
        ],
        files=[File(content=b"%PDF-1.4", filename="report.pdf", mime_type="application/pdf")],
    )
    built = _Built(tmp_path, config, reply)

    await _turn(built, ModelRequest(messages=[message]))

    content = built.body()["messages"][0]["content"]
    assert [part["type"] for part in content] == [
        "text",
        "image_url",
        "input_audio",
        *["video_url"] * 5,
        "file",
    ]
    assert [part["video_url"]["url"] for part in content if part["type"] == "video_url"] == [
        f"data:video/quicktime;base64,{base64.b64encode(b'qt-bytes').decode()}",
        f"data:video/webm;base64,{base64.b64encode(b'webm-bytes').decode()}",
        f"data:video/x-custom;base64,{base64.b64encode(b'custom-bytes').decode()}",
        f"data:video/quicktime;base64,{base64.b64encode(b'mov-bytes').decode()}",
        f"data:video/mp4;base64,{base64.b64encode(b'bin-bytes').decode()}",
    ]

    link = Message(role="user", content="Link", videos=[Video(url="https://example.com/clip.mp4")])
    await _adapter_turn(built, ModelRequest(messages=[link]))
    assert built.body(1)["messages"][0]["content"] == [
        {"type": "text", "text": "Link"},
        {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
    ]


@pytest.mark.asyncio
async def test_openrouter_responses_sends_input_video_parts_and_omits_empty_videos(tmp_path: Path) -> None:
    """OpenRouter Responses sends input_video parts in canonical order and leaves empty-video content untouched."""
    clip = tmp_path / "clip.mov"
    clip.write_bytes(b"mov-bytes")
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    reply = _responses_reply(*_text_events("ok"), _completed())
    message = Message(
        role="user",
        content="Inspect",
        images=[Image(content=b"\x89PNG\r\n\x1a\n" + bytes(8), mime_type="image/png")],
        videos=[
            Video(content=b"mp4-bytes", mime_type="video/mp4"),
            Video(filepath=str(clip)),
            Video(content=b""),
            Video(filepath=str(empty)),
        ],
        files=[File(content=b"%PDF-1.4", filename="report.pdf", mime_type="application/pdf")],
    )
    built = _Built(tmp_path, _OPENROUTER_RESPONSES, reply)

    await _turn(built, ModelRequest(messages=[message]))

    content = built.body()["input"][0]["content"]
    part_types = [part["type"] for part in content]
    assert part_types == ["input_text", "input_image", "input_video", "input_video", "input_file"]
    assert [part["video_url"] for part in content if part["type"] == "input_video"] == [
        f"data:video/mp4;base64,{base64.b64encode(b'mp4-bytes').decode()}",
        f"data:video/quicktime;base64,{base64.b64encode(b'mov-bytes').decode()}",
    ]

    link = Message(role="user", content="Link", videos=[Video(url="https://example.com/clip.mp4")])
    await _adapter_turn(built, ModelRequest(messages=[link]))
    assert built.body(1)["input"][0]["content"] == [
        {"type": "input_text", "text": "Link"},
        {"type": "input_video", "video_url": "https://example.com/clip.mp4"},
    ]

    empty_msg = Message(role="user", content="Plain", videos=[Video(content=b""), Video(filepath=str(empty))])
    await _turn(built, ModelRequest(messages=[empty_msg]))
    assert built.body(2)["input"][0]["content"] == "Plain"


@pytest.mark.asyncio
async def test_llama_cpp_sends_native_video(tmp_path: Path) -> None:
    """llama.cpp takes the original bytes in a Chat video_url part."""
    config = {"provider": "llama_cpp", "id": "glimmer"}
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))
    video = Video(id="att_clip", content=b"clip", mime_type="video/mp4")

    await _turn(built, ModelRequest(messages=[Message(role="user", content="Watch", videos=[video])]))

    assert built.body()["messages"][0]["content"] == [
        {"type": "text", "text": "Watch"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,Y2xpcA=="}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "codex"])
async def test_astra_responses_sends_inline_audio_with_image(tmp_path: Path, provider: str) -> None:
    """Responses sends audio as a data URL alongside the other attachments, but does not replay answered audio."""
    config = (
        _ASTRA_RESPONSES
        if provider == "openai"
        else {
            "provider": "codex",
            "id": "gpt-6.3-astra",
            "extra_kwargs": {"codex_home": "<codex_home>"},
        }
    )
    built = _Built(tmp_path, config, _responses_reply(*_text_events("ok"), _completed()))
    clip = tmp_path / "opaque.bin"
    clip.write_bytes(b"clip")
    message = Message(
        role="user",
        content="Listen",
        images=[Image(content=b"image", mime_type="image/png")],
        audio=[Audio(id="att_clip", filepath=str(clip), mime_type="audio/mpeg")],
    )

    answer = await _turn(built, ModelRequest(messages=[message]))
    await _turn(built, ModelRequest(messages=[message, answer.message, Message(role="user", content="Next")]))

    assert built.body()["input"][0]["content"] == [
        {"type": "input_text", "text": "Listen"},
        {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
        {"type": "input_audio", "audio_url": "data:audio/mpeg;base64,Y2xpcA=="},
    ]
    assert _ANSWERED_AUDIO_MARKER in built.body(1)["input"][0]["content"][0]["text"]
    assert "input_audio" not in json.dumps(built.body(1))


def _files_reply(file_id: str) -> httpx.Response:
    return httpx.Response(200, json={"id": file_id, "object": "file", "purpose": "user_data"})


@pytest.mark.asyncio
async def test_astra_hosted_video_is_temporary_and_reuploaded_from_history(tmp_path: Path) -> None:
    """Each request that includes video uses a fresh upload, with neither reference nor read output saved for replay."""
    outputs = [
        {"type": "video_read_call", "file_id": "file-first", "call_id": "vread"},
        {"type": "video_read_call_output", "output": {"frames": ["private frames"]}, "call_id": "vread"},
    ]
    wire = Wire(
        _files_reply("file-first"),
        encoded_response(_responses_reply(*_text_events("Saw video"), _completed(outputs))),
        httpx.Response(200, json={"id": "file-first", "deleted": True, "object": "file"}),
        _files_reply("file-next"),
        encoded_response(_responses_reply(*_text_events("Saw it again"), _completed())),
        httpx.Response(200, json={"id": "file-next", "deleted": True, "object": "file"}),
    )
    config = {**_ASTRA_RESPONSES, "extra_kwargs": {"extra_body": {"tools": [{"type": "web_search"}]}}}
    provider = pipeline_provider(openai_family_adapter(config, tmp_path, wire.respond))
    clip = tmp_path / "private-upload.mp4"
    clip.write_bytes(b"pretend-video-bytes")
    message = Message(role="user", content="Watch", videos=[Video(id="att_video", filepath=str(clip))])
    observed: list[str] = []

    async def on_send(body: dict[str, Any]) -> None:
        observed.append(json.dumps(body))

    request = ModelRequest(messages=[message], on_send=on_send)
    assert provider.request_tokens(request) > 0
    assert provider.context_key(request) is not None
    assert not wire.requests
    with bind_request_headers(lambda: {"OpenAI-Project": "project-test"}):
        result = await complete(provider, request)
        await complete(provider, replace(request, messages=[message, result.message, _user("Again")]))

    assert [(req.method, req.url.path) for req in wire.requests] == [
        ("POST", "/v1/files"),
        ("POST", "/v1/responses"),
        ("DELETE", "/v1/files/file-first"),
        ("POST", "/v1/files"),
        ("POST", "/v1/responses"),
        ("DELETE", "/v1/files/file-next"),
    ]
    assert {req.headers["openai-project"] for req in wire.requests} == {"project-test"}
    for upload_index, file_id in [(0, "file-first"), (3, "file-next")]:
        upload = wire.requests[upload_index].content
        assert b"pretend-video-bytes" in upload
        assert b"private-upload" not in upload
        assert b'name="expires_after[seconds]"\r\n\r\n3600' in upload
        assert b'name="purpose"\r\n\r\nuser_data' in upload
        body = wire.body(upload_index + 1)
        assert body["store"] is False
        assert "previous_response_id" not in body
        assert body["tools"] == [{"type": "web_search"}, {"type": "video_read", "execution": "server"}]
        assert body["input"][0]["content"][1] == {
            "type": "input_video_reference",
            "execution": "server",
            "file_id": file_id,
        }
    for value in (*observed, json.dumps(result.message.provider_data), json.dumps(wire.body(4))):
        assert all(private not in value for private in ("file-first", "private frames", "private-upload"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"extra_kwargs": {"store": False}},
        {"extra_kwargs": {"request_params": {"tool_choice": "none"}}},
        {"tags": ["zdr"]},
        {"extra_kwargs": {"extra_body": {"input": "authored"}}},
        {"extra_kwargs": {"client_params": {"base_url": "https://proxy.example/v1"}}},
        {"id": "gpt-6.2-sol"},
        {"provider": "codex", "api": None, "extra_kwargs": {"codex_home": "<codex_home>"}},
    ],
)
async def test_astra_hosted_video_never_uploads_on_inapplicable_routes(tmp_path: Path, change: dict[str, Any]) -> None:
    """No Files request runs for overridden input, a nonofficial route, ZDR, or an unsupported model."""
    built = _Built(tmp_path, {**_ASTRA_RESPONSES, **change}, _responses_reply(*_text_events("OK"), _completed()))
    await _turn(built, ModelRequest(messages=[Message(role="user", content="Watch", videos=[Video(content=b"clip")])]))
    assert len(built.requests) == 1
    assert built.requests[0].url.path.endswith("/responses")
    assert "video_read" not in json.dumps(built.body())


@pytest.mark.asyncio
async def test_astra_tool_free_request_does_not_upload_video(tmp_path: Path) -> None:
    """A request that forbids tools cannot inspect hosted video or send a file to the Files API."""
    built = _Built(tmp_path, _ASTRA_RESPONSES, _responses_reply(*_text_events("OK"), _completed()))
    message = Message(role="user", content="Watch", videos=[Video(content=b"clip")])
    await _turn(built, ModelRequest(messages=[message]).without_tools())

    assert [request.url.path for request in built.requests] == ["/v1/responses"]
    assert "Video not inspected" in json.dumps(built.body())
    assert "video_read" not in json.dumps(built.body())
    assert "input_video_reference" not in json.dumps(built.body())


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_upload", [False, True])
async def test_astra_hosted_video_cannot_redirect_to_another_origin(tmp_path: Path, redirect_upload: bool) -> None:
    """A 307 cannot move either the original bytes or the reference off the admitted destination."""
    redirect = httpx.Response(307, headers={"Location": "https://unapproved.example/video"})
    replied = encoded_response(_responses_reply(*_text_events("OK"), _completed()))
    deleted = httpx.Response(200, json={"id": "file-first", "deleted": True, "object": "file"})
    wire = Wire(*([redirect] if redirect_upload else [_files_reply("file-first"), redirect, deleted]), replied)
    runtime = replace(_runtime(tmp_path), http_client=wire.client)
    wire.client.follow_redirects = True
    provider = pipeline_provider(build_provider(ModelConfig(**_ASTRA_RESPONSES), runtime))
    message = Message(role="user", content="Watch", videos=[Video(content=b"clip")])

    await complete(provider, ModelRequest(messages=[message]))

    assert {request.url.host for request in wire.requests} == {"api.openai.com"}
    assert [request.url.path for request in wire.requests] == [
        "/v1/files",
        *([] if redirect_upload else ["/v1/responses", "/v1/files/file-first"]),
        "/v1/responses",
    ]
    assert _FALLBACK_MARKER in json.dumps(wire.body())


@pytest.mark.asyncio
async def test_astra_cancellation_during_upload_still_deletes_the_file(tmp_path: Path) -> None:
    """Cancellation after the upload starts awaits its ID for cleanup without sending a model request."""
    started, finish_upload = asyncio.Event(), asyncio.Event()
    calls: list[tuple[str, str]] = []

    async def respond(req: httpx2.Request) -> httpx2.Response:
        calls.append((req.method, req.url.path))
        if req.method == "POST":
            started.set()
            await finish_upload.wait()
            return httpx2.Response(200, json={"id": "file-owned", "object": "file", "purpose": "user_data"})
        return httpx2.Response(200, json={"id": "file-owned", "deleted": True, "object": "file"})

    runtime = replace(_runtime(tmp_path), http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)))
    provider = build_provider(ModelConfig(**_ASTRA_RESPONSES), runtime)
    message = Message(role="user", content="Watch", videos=[Video(content=b"video")])
    task = asyncio.create_task(complete(provider, ModelRequest(messages=[message])))
    await asyncio.wait_for(started.wait(), timeout=3)
    task.cancel()
    finish_upload.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == [("POST", "/v1/files"), ("DELETE", "/v1/files/file-owned")]


@pytest.mark.asyncio
@pytest.mark.parametrize("reject_upload", [False, True])
async def test_astra_rejection_keeps_image_and_deletes_only_owned_files(tmp_path: Path, reject_upload: bool) -> None:
    """An upload or model rejection keeps the other media and removes every temporary reference from the retry."""
    rejected = httpx.Response(
        400,
        json={
            "error": {
                "message": "Invalid video: file-first",
                "type": "invalid_request_error",
                "param": "input[0].content[2]",
            },
        },
    )
    prepared = (
        []
        if reject_upload
        else [
            _files_reply("file-first"),
            rejected,
            httpx.Response(200, json={"id": "file-first", "deleted": True, "object": "file"}),
        ]
    )
    wire = Wire(*(prepared or [rejected]), encoded_response(_responses_reply(*_text_events("No clip"), _completed())))
    provider = pipeline_provider(openai_family_adapter(_ASTRA_RESPONSES, tmp_path, wire.respond))
    message = Message(
        role="user",
        content="Watch",
        images=[Image(content=b"photo")],
        videos=[Video(id="att_clip", content=b"video")],
    )
    await complete(provider, ModelRequest(messages=[message]))

    assert [req.url.path for req in wire.requests] == [
        "/v1/files",
        *([] if reject_upload else ["/v1/responses", "/v1/files/file-first"]),
        "/v1/responses",
    ]
    assert [part["type"] for part in wire.body()["input"][0]["content"]] == ["input_text", "input_image"]
    assert _FALLBACK_MARKER in wire.body()["input"][0]["content"][0]["text"]


def test_video_capabilities_for_existing_routes(tmp_path: Path) -> None:
    """OpenRouter and llama.cpp admit video while unsupported models and Chat routes omit it."""
    runtime = _runtime(tmp_path)
    or_chat = build_provider(ModelConfig(provider="openrouter", id="google/gemini-4-neon"), runtime).capabilities
    or_resp = build_provider(
        ModelConfig(
            provider="openai",
            id="google/gemini-4-neon",
            api="responses",
            extra_kwargs={"base_url": "https://openrouter.ai/api/v1"},
        ),
        runtime,
    ).capabilities
    openai_chat = build_provider(
        ModelConfig(provider="openai", id="gpt-6-astra", api="chat_completions"),
        runtime,
    ).capabilities
    openai_resp = build_provider(
        ModelConfig(provider="openai", id="gpt-6-astra", api="responses"),
        runtime,
    ).capabilities

    assert (or_chat.omitted_media, or_chat.url_media) == (frozenset(), frozenset({"image"}))
    assert (or_resp.omitted_media, or_resp.url_media) == (frozenset({"audio"}), frozenset({"file", "image"}))
    assert "video" in openai_chat.omitted_media
    assert openai_resp.omitted_media == frozenset({"audio", "video"})
    assert "video" not in build_provider(ModelConfig(provider="llama_cpp", id="m"), runtime).capabilities.omitted_media
    for route in ("azure", "deepseek", "zai", "kimi", "groq", "cerebras"):
        assert "video" in build_provider(ModelConfig(provider=route, id="m"), runtime).capabilities.omitted_media


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "reply"),
    [
        (_OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop"))),
        (_OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed())),
    ],
    ids=["chat", "responses"],
)
async def test_attachments_deleted_since_their_turn_are_sent_as_the_media_note(
    tmp_path: Path,
    model_config: dict[str, Any],
    reply: dict[str, Any],
) -> None:
    """A turn whose attachment files were cleaned up still runs: its text is sent with the media fallback's note.

    The first attempt finds the photo gone and the retry without it the report, so neither attempt reaches the
    provider, and the request goes once without any of the media.
    """
    gone = tmp_path / "cleaned-up"
    photo, report = gone / "att_photo.png", gone / "att_report.pdf"
    earlier = Message(
        role="user",
        content="Compare these.",
        images=[Image(id="att_photo", filepath=str(photo), mime_type="image/png")],
        files=[File(id="att_report", filepath=str(report), mime_type="application/pdf")],
    )
    built = _Built(tmp_path, model_config, reply)

    with capture_logs() as logs:
        await _turn(built, ModelRequest(messages=[earlier, _user("Which is newer?")]))

    body = built.body()
    sent = body["messages"][0] if "messages" in body else body["input"][0]
    assert sent["content"] == f"Compare these.\n\n{_FALLBACK_MARKER}\n{INLINE_MEDIA_FALLBACK_PROMPT}"
    assert [log["path"] for log in logs if log["event"] == "media_file_unreadable"] == [str(photo), str(report)]
    assert len(built.requests) == 1


# --- Errors ---------------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "error_type", "retryable"),
    [
        (400, {"error": {"message": "too long", "code": "context_length_exceeded"}}, ContextWindowExceeded, False),
        (400, {"error": {"message": "Unknown parameter: 'x'", "code": "unknown_parameter"}}, InvalidRequest, False),
        (429, {"error": {"message": "slow down"}}, RateLimited, True),
        (503, {"error": {"message": "overloaded"}}, ProviderUnavailable, True),
        (401, {"error": {"message": "bad key"}}, AuthenticationFailed, False),
    ],
)
async def test_http_errors_map_to_typed_provider_errors(
    tmp_path: Path,
    status: int,
    body: dict[str, Any],
    error_type: type[ProviderError],
    retryable: bool,
) -> None:
    built = _Built(tmp_path, _OPENAI_CHAT, _json_reply(body, status=status))

    with pytest.raises(ProviderError) as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert type(info.value) is error_type
    assert (info.value.status_code, info.value.retryable, info.value.provider) == (status, retryable, "OpenAI")
    assert str(info.value) == body["error"]["message"]
    assert len(built.requests) == 1, "the SDK client never retries; the pipeline alone does"


@pytest.mark.asyncio
async def test_a_retry_after_date_reaches_the_pipeline_as_the_seconds_until_it(tmp_path: Path) -> None:
    """A custom endpoint that answers a 429 with an HTTP-date ``Retry-After`` is waited out as the SDK waited it out."""
    retry_at = datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=30)
    reply = _json_reply({"error": {"message": "slow down"}}, status=429)
    reply["headers"]["retry-after"] = format_datetime(retry_at, usegmt=True)
    config = {"provider": "llama_cpp", "id": "qwen", "extra_kwargs": {"base_url": "https://llm.example/v1"}}
    built = _Built(tmp_path, config, reply)

    with pytest.raises(RateLimited) as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert info.value.retry_after_seconds is not None
    assert 25.0 < info.value.retry_after_seconds <= 30.0


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [520, 522, 524])
async def test_a_cdn_origin_failure_in_front_of_a_custom_endpoint_is_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    """A Cloudflare origin failure is a server error the request pipeline retries, as the SDK did before it."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    replies = [
        _json_reply({"error": {"message": "A timeout occurred"}}, status=status),
        _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
    ]
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(replies[len(sent) - 1])

    config = {"provider": "llama_cpp", "id": "qwen", "extra_kwargs": {"base_url": "https://llm.example/v1"}}
    provider = pipeline_provider(openai_family_adapter(config, tmp_path, respond))

    turn = await complete(provider, ModelRequest(messages=[_user()]))

    assert (turn.content, len(sent)) == ("ok", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "header", "value", "seconds"),
    [
        (_OPENAI_CHAT, "retry-after", "2", 2.0),
        (
            {
                "provider": "azure",
                "id": "gpt-6-astra",
                "api_key": "test-key",
                "extra_kwargs": {"azure_endpoint": "https://r.openai.azure.com"},
            },
            "retry-after-ms",
            "30000",
            30.0,
        ),
    ],
    ids=["openai-seconds", "azure-milliseconds"],
)
async def test_a_retry_after_header_rides_on_the_typed_error(
    tmp_path: Path,
    model_config: dict[str, Any],
    header: str,
    value: str,
    seconds: float,
) -> None:
    """The provider's ``Retry-After`` hint, Azure's ``retry-after-ms`` too, reaches the pipeline, which waits it out."""
    reply = _json_reply({"error": {"message": "slow down"}}, status=429)
    reply["headers"][header] = value
    built = _Built(tmp_path, model_config, reply)

    with pytest.raises(RateLimited) as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert (info.value.retry_after_seconds, len(built.requests)) == (seconds, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "retryable"),
    [
        ({"message": "Overloaded", "type": "overloaded_error"}, True),
        ({"message": "Slow down", "code": 529}, True),
        ({"message": "Timed out", "code": "408"}, True),
        ({"message": "Bad input", "code": "400"}, False),
    ],
    ids=["overloaded-type", "overloaded-status", "transient-status", "client-status"],
)
async def test_mid_stream_error_events_are_retryable_when_transient(
    tmp_path: Path,
    error: dict[str, Any],
    retryable: bool,
) -> None:
    """An error event inside a committed stream is retried for the shared rate-limit and transient statuses."""
    reply = _chat_reply({"data": {"error": error}})
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    with pytest.raises(ProviderError) as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert info.value.retryable is retryable


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "error_type", "user_message"),
    [
        (
            {"message": "Rate limit exceeded: free-models-per-min", "code": 429},
            RateLimited,
            "⏱️ Rate limit reached — The model hit OpenAI's rate limit. Try again shortly.",
        ),
        (
            {"message": "Slow down", "code": 529},
            ProviderUnavailable,
            "⚠️ OpenAI unavailable — The model could not complete the reply. Try again shortly.",
        ),
        (
            {"message": "Service Unavailable", "code": 503},
            ProviderUnavailable,
            "⚠️ OpenAI unavailable — The model could not complete the reply. Try again shortly.",
        ),
    ],
    ids=["429", "529", "503"],
)
async def test_a_stream_error_event_reads_as_the_status_its_code_names(
    tmp_path: Path,
    error: dict[str, Any],
    error_type: type[ProviderError],
    user_message: str,
) -> None:
    """A stream's error event reads as the HTTP status its code names does: 429 rate-limited, 529 and 503 unavailable."""
    reply = _chat_reply({"data": {"error": error}})
    built = _Built(tmp_path, _OPENAI_CHAT, reply)

    with pytest.raises(ProviderError) as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert describe_reply_error(info.value).plain_text == user_message
    assert type(info.value) is error_type


@pytest.mark.asyncio
async def test_a_context_window_error_inside_a_stream_is_typed(tmp_path: Path) -> None:
    """A server that reports an overlong request after the stream started still triggers history compaction."""
    error = {
        "message": "This model's maximum context length is 131072 tokens.",
        "type": "invalid_request_error",
        "code": "context_length_exceeded",
    }
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, _chat_reply({"data": {"error": error}}))

    with pytest.raises(ContextWindowExceeded, match="maximum context length") as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert (info.value.provider_code, info.value.retryable) == ("context_length_exceeded", False)


@pytest.mark.asyncio
async def test_a_stream_error_event_whose_error_is_text_reads_as_that_text(tmp_path: Path) -> None:
    """An error event that carries its error as a bare string is classified by the string, not the SDK's placeholder."""
    error = "This model's maximum context length is 131072 tokens."
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, _chat_reply({"data": {"error": error}}))

    with pytest.raises(ContextWindowExceeded, match="maximum context length"):
        await _adapter_turn(built, ModelRequest(messages=[_user()]))


@pytest.mark.asyncio
async def test_an_error_body_without_a_message_reports_the_response_text(tmp_path: Path) -> None:
    """Servers that answer outside the OpenAI error shape still surface what they said."""
    built = _Built(tmp_path, {"provider": "llama_cpp", "id": "qwen"}, _json_reply({"detail": "Not Found"}, status=404))
    request = ModelRequest(messages=[_user()], overrides=RequestOverrides(transient_retries="caller"))

    with pytest.raises(InvalidRequest) as info:
        await _turn(built, request)

    assert (str(info.value), info.value.status_code) == ('{"detail": "Not Found"}', 404)


def test_an_sdk_failure_without_text_is_named_by_its_type() -> None:
    """A failure the SDK raises without text reports its type name, so the reply says what failed."""
    error = provider_error(RuntimeError(), provider="OpenAI Chat")

    assert (type(error), str(error)) == (ProviderError, "RuntimeError")


def test_a_proxy_error_page_becomes_a_retryable_error_with_its_text() -> None:
    """A proxy in front of the endpoint answers 502 with an HTML page, which the SDK keeps as the error body."""
    page = "<html><body>502 Bad Gateway</body></html>"
    response = httpx.Response(502, text=page, request=httpx.Request("POST", "https://proxy.test/v1/chat/completions"))

    error = provider_error(openai.InternalServerError(page, response=response, body=page), provider="OpenAI Chat")

    assert type(error) is ProviderUnavailable
    assert (str(error), error.status_code, error.retryable) == (page, 502, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "variable", "reply", "authorization"),
    [
        (
            {"provider": "codex", "id": "gpt-6.1-sol"},
            "CODEX_HOME",
            _responses_reply(*_text_events("ok"), _completed()),
            "Bearer eyJ",
        ),
        (
            {"provider": "kimi", "id": "k3"},
            "KIMI_CODE_HOME",
            _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
            "Bearer parity-kimi-token",
        ),
    ],
    ids=["codex", "kimi"],
)
@pytest.mark.parametrize("source", ["env-file", "env-file-under-blank-export", "authored-wins"])
async def test_a_cli_login_home_set_in_the_env_file_is_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_config: dict[str, Any],
    variable: str,
    reply: dict[str, Any],
    authorization: str,
    source: str,
) -> None:
    """``CODEX_HOME`` and ``KIMI_CODE_HOME`` in the ``.env`` beside the config locate the CLI's saved login.

    A blank export is unset, a home the model authors wins, and the user's own home holds no login, so neither test
    can find one there.
    """
    authored = source == "authored-wins"
    monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    homes = {"CODEX_HOME": ("<codex_home>", "codex_home"), "KIMI_CODE_HOME": ("<kimi_home>", "kimi_home")}
    placeholder, setting = homes[variable]
    login_home = write_cli_logins(tmp_path)[placeholder]
    if authored:
        model_config = {**model_config, "extra_kwargs": {setting: login_home}}
    env_home = tmp_path / "no-login" if authored else login_home
    (tmp_path / ".env").write_text(f"{variable}={env_home}\n", encoding="utf-8")
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(reply)

    exported = {variable: ""} if source == "env-file-under-blank-export" else {}
    runtime = replace(
        _runtime(tmp_path, **exported),
        http_client=httpx2.AsyncClient(transport=httpx2_transport(respond)),
    )

    await complete(build_provider(ModelConfig(**model_config), runtime), ModelRequest(messages=[_user()]))

    assert sent[0].headers["authorization"].startswith(authorization)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "variable", "placeholder"),
    [
        ({"provider": "openai", "id": "gpt-4.1"}, "OPENAI_API_KEY", "your-openai-key-here"),
        ({"provider": "openrouter", "id": "z-ai/glm-5.3"}, "OPENROUTER_API_KEY", "your-openrouter-key-here"),
        (
            {
                "provider": "azure",
                "id": "gpt-6-astra",
                "extra_kwargs": {"azure_endpoint": "https://r.openai.azure.com"},
            },
            "AZURE_OPENAI_API_KEY",
            "your-azure-openai-key-here",
        ),
    ],
    ids=["openai", "openrouter", "azure"],
)
async def test_a_starter_placeholder_key_is_a_missing_key(
    tmp_path: Path,
    model_config: dict[str, Any],
    variable: str,
    placeholder: str,
) -> None:
    """An unedited starter ``.env`` value is no key, so the reply says how to connect one instead of sending it."""
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(401, json={"error": {"message": "Incorrect API key provided"}})

    paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={variable: placeholder},
    )
    runtime = provider_runtime(paths, http_client=httpx2.AsyncClient(transport=httpx2_transport(respond)))
    adapter = build_provider(ModelConfig(**model_config), runtime)

    with pytest.raises(AuthenticationFailed) as info:
        await complete(adapter, ModelRequest(messages=[_user()]))

    assert (info.value.code, sent) == ("missing_api_key", [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "reply", "message", "provider"),
    [
        ({"provider": "openrouter", "id": "z-ai/glm-5.3"}, _chat_reply(), "OPENROUTER_API_KEY not set", "OpenRouter"),
        (
            {"provider": "openrouter", "api": "responses", "id": "openai/gpt-6.2-sol"},
            _responses_reply(),
            "OPENROUTER_API_KEY not set",
            "OpenRouter",
        ),
        (
            {"provider": "openai", "api": "responses", "id": "gpt-6-astra"},
            _responses_reply(),
            "OPENAI_API_KEY not set",
            "OpenAI",
        ),
        (
            {
                "provider": "azure",
                "id": "gpt-6-astra",
                "extra_kwargs": {"azure_endpoint": "https://r.openai.azure.com"},
            },
            _chat_reply(),
            "Please provide one of: AZURE_OPENAI_API_KEY environment variable, azure_ad_token, or",
            "Azure",
        ),
    ],
    ids=["openrouter-chat", "openrouter-responses", "openai-responses", "azure"],
)
async def test_missing_api_key_fails_at_the_first_request(
    tmp_path: Path,
    model_config: dict[str, Any],
    reply: dict[str, Any],
    message: str,
    provider: str,
) -> None:
    """The error names the route's provider, as every other error of the route does."""
    built = _Built(tmp_path, model_config, reply)

    with pytest.raises(ProviderError, match=message) as info:
        await _turn(built, ModelRequest(messages=[_user()]))

    assert (info.value.status_code, info.value.code, built.requests) == (401, "missing_api_key", [])
    assert info.value.provider == provider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "home_key", "reply", "message"),
    [
        ({"provider": "kimi_code", "id": "k3"}, "kimi_home", _chat_reply(), "Kimi Code credentials not found"),
        ({"provider": "codex", "id": "gpt-6.1-sol"}, "codex_home", _responses_reply(), "Codex auth file not found"),
    ],
    ids=["kimi", "codex"],
)
async def test_a_missing_cli_login_fails_the_request_before_sending(
    tmp_path: Path,
    model_config: dict[str, Any],
    home_key: str,
    reply: dict[str, Any],
    message: str,
) -> None:
    """Without a CLI login the request fails as an authentication error the user fixes by logging in."""
    logged_out = tmp_path / "logged-out"
    logged_out.mkdir()
    built = _Built(tmp_path, {**model_config, "extra_kwargs": {home_key: str(logged_out)}}, reply)

    with pytest.raises(AuthenticationFailed, match=message) as info:
        await _turn(built, ModelRequest(messages=[_user()]))

    assert info.value.status_code == 401
    assert built.requests == []


@pytest.mark.asyncio
async def test_a_codex_login_without_an_account_sends_no_account_header(tmp_path: Path) -> None:
    """A ChatGPT login without an account id still works; the account header is simply left out."""
    codex_home = tmp_path / "login"
    codex_home.mkdir()
    tokens = {"access_token": unsigned_jwt({"exp": 4102444800}), "refresh_token": "refresh-value"}
    (codex_home / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": tokens}), encoding="utf-8")
    model_config = {"provider": "codex", "id": "gpt-6.1-sol", "extra_kwargs": {"codex_home": str(codex_home)}}
    built = _Built(tmp_path, model_config, _responses_reply(*_text_events("ok"), _completed()))

    await _turn(built, ModelRequest(messages=[_user()]))

    headers = built.requests[0].headers
    assert headers["authorization"] == f"Bearer {tokens['access_token']}"
    assert "chatgpt-account-id" not in headers


@pytest.mark.asyncio
async def test_a_codex_request_sends_no_temperature_override_on_any_model(tmp_path: Path) -> None:
    """Codex rejects a temperature, so even a model outside the default-sampling families sends none."""
    codex_home = tmp_path / "login"
    codex_home.mkdir()
    tokens = {"access_token": unsigned_jwt({"exp": 4102444800}), "refresh_token": "refresh-value"}
    (codex_home / "auth.json").write_text(json.dumps({"auth_mode": "chatgpt", "tokens": tokens}), encoding="utf-8")
    model_config = {"provider": "codex", "id": "o4-mini", "extra_kwargs": {"codex_home": str(codex_home)}}
    built = _Built(tmp_path, model_config, _responses_reply(*_text_events("ok"), _completed()))

    await _turn(built, ModelRequest(messages=[_user()], overrides=RequestOverrides(temperature=0.2)))

    assert "temperature" not in built.body()


@pytest.mark.asyncio
async def test_codex_cache_routing_checks_the_account_at_assessment_and_borrow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the borrowed account affects Codex routing, and its stamp survives a switch mid-stream."""
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-project")
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    home = tmp_path / "login"
    home.mkdir()
    access_token = unsigned_jwt({"exp": 4102444800})

    def login(account: str, token: str = access_token) -> None:
        auth = {"auth_mode": "chatgpt", "tokens": {"account_id": account, "access_token": token}}
        (home / "auth.json").write_text(json.dumps(auth), encoding="utf-8")

    login("account-a")
    built = _Built(
        tmp_path,
        {"provider": "codex", "id": "gpt-6.2-sol", "extra_kwargs": {"codex_home": str(home), "store": True}},
        _responses_reply(*_text_events("ok"), _completed()),
    )
    request = ModelRequest(messages=[_user()])
    warm = replace(request, overrides=RequestOverrides(warm_cache_only=True))
    account_a_route = built.adapter.cache_route_key
    turn = None
    async for event in built.adapter.stream(warm):
        if isinstance(event, TextDelta):
            login("account-b")
        elif isinstance(event, TurnCompleted):
            turn = event
    assert turn is not None
    answer = turn.message
    stamp_request_identity(answer, built.adapter, request)
    assert answer.meta.cache_routing == account_a_route != built.adapter.cache_route_key
    answer.created_at = 1000
    followup = replace(request, messages=[*request.messages, answer, _user("Continue.")])
    assert assess_request_prompt_cache(built.adapter, followup, now=1001).reason == "routing_mismatch"

    login("account-a")
    # The model loop digested the newly logged-in account; align the prefix to the originally dispatched account
    # so the next checks isolate the read-only static account assessment.
    answer.meta = replace(answer.meta, request_identity=None)
    stamp_request_identity(answer, built.adapter, request)
    login("account-a", "rotated-dummy-token")
    assert assess_request_prompt_cache(built.adapter, followup, now=1001).is_warm
    login("account-b")
    assert assess_request_prompt_cache(built.adapter, followup, now=1001).reason == "routing_mismatch"

    borrow = borrow_codex_key

    def switch_login(*, codex_home: str | Path | None) -> tuple[str, str | None]:
        login("account-b")
        return borrow(codex_home=codex_home)

    monkeypatch.setattr(openai_build, "borrow_codex_key", switch_login)
    login("account-a")
    with pytest.raises(WarmCacheUnavailableError, match=r"^routing_key_mismatch$"):
        await _adapter_turn(built, replace(followup, overrides=RequestOverrides(warm_cache_only=True)))
    assert len(built.requests) == 1

    login("account-a")
    changed = await _adapter_turn(built, followup)
    assert [sent.headers["chatgpt-account-id"] for sent in built.requests] == ["account-a", "account-b"]
    assert built.requests[0].headers["openai-organization"] == "ambient-org"
    assert built.requests[0].headers["openai-project"] == "ambient-project"
    assert changed.message.meta.cache_routing == built.adapter.cache_route_key != answer.meta.cache_routing
    assert "previous_response_id" not in built.body(1)
    assert "account-" not in json.dumps(built.adapter.model_params)


# --- Responses lifecycle --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "heartbeat"),
    [
        (None, True),
        ([], True),
        ("proxy", True),
        ({}, True),
        ({"type": None}, True),
        ({"type": 123}, True),
        ({"type": ""}, True),
        ({"type": "keepalive"}, True),
        ({"type": "response.keepalive"}, True),
        ({"type": "proxy.status"}, True),
        ({"type": "response.output_text.delta"}, False),
        ({"type": "response.function_call_arguments.delta"}, False),
        ({"type": "response.reasoning_summary_text.delta"}, False),
        ({"type": "response.reasoning_text.delta"}, False),
        ({"type": "response.output_item.added"}, False),
        ({"type": "response.output_item.done"}, False),
        ({"type": "response.web_search_call.searching"}, False),
        ({"type": "response.code_interpreter_call.interpreting"}, False),
        ({"type": "response.file_search_call.in_progress"}, False),
        ({"type": "response.mcp_call.in_progress"}, False),
        ({"type": "response.compaction.in_progress"}, False),
        ({"type": "response.completed"}, False),
        ({"type": "response.incomplete"}, False),
        ({"type": "response.failed"}, False),
        ({"type": "error"}, False),
    ],
)
def test_responses_heartbeats_are_not_response_activity(fields: object, heartbeat: bool) -> None:
    """The SDK can decode unrecognized or untyped frames, alongside semantic events and errors."""
    assert is_heartbeat_event(fields) is heartbeat


def test_responses_empty_usage_is_a_zero_report() -> None:
    stream = ResponsesStream("openai", None, False, None, "")
    event = {"type": "response.completed", "response": {"status": "completed", "usage": {}}}

    for malformed in (None, [], {"type": []}, {"type": "response.output_item.added", "item": []}):
        assert stream.add(malformed) == []
        assert usage_report(malformed) is None
    assert usage_report(event) == UsageReported(MessageMetrics(tokens=TokenCounts()), final=False)
    stream.add(event)
    assert stream.finish().usage == MessageMetrics(tokens=TokenCounts())


def test_responses_usage_normalizes_wire_integers() -> None:
    stream = ResponsesStream("openai", None, False, None, "")
    usage = {
        "input_tokens": "12",
        "output_tokens": 3.0,
        "total_tokens": "15.0",
        "input_tokens_details": {"cached_tokens": 8.0, "cache_write_tokens": "1"},
        "output_tokens_details": {"reasoning_tokens": "1"},
    }
    event = {"type": "response.completed", "response": _response(usage=usage)}
    metrics = MessageMetrics(
        tokens=TokenCounts(
            input_tokens=12,
            output_tokens=3,
            total_tokens=15,
            cache_read_tokens=8,
            cache_write_tokens=1,
            reasoning_tokens=1,
        ),
    )

    report = usage_report(event)
    assert report is not None
    assert report == UsageReported(metrics, final=False)
    assert all(type(count) is int for count in report.usage.tokens.to_dict().values())
    stream.add(event)
    assert stream.finish().usage == metrics


@pytest.mark.asyncio
async def test_responses_error_event_is_classified_by_its_code(tmp_path: Path) -> None:
    """The event's code names the failure; the event has no HTTP status of its own."""
    error = {"type": "error", "sequence_number": 1, "code": "server_error", "message": "boom", "param": None}
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(_text_events("")[0], error))

    with pytest.raises(ProviderUnavailable) as info:
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert (info.value.status_code, info.value.provider_code, str(info.value)) == (None, "server_error", "boom")
    assert info.value.provider == "OpenAI"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "error_type"),
    [("context_length_exceeded", ContextWindowExceeded), ("server_error", ProviderUnavailable)],
)
async def test_failed_response_reports_its_usage_before_raising(
    tmp_path: Path,
    code: str,
    error_type: type[ProviderError],
) -> None:
    failed = {
        "type": "response.failed",
        "sequence_number": 2,
        "response": _response("failed", error={"code": code, "message": "Rejected", "resets_in_seconds": 3}),
    }
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(_text_events("")[0], failed))
    events: list[Any] = []
    attempts: list[ProviderCall] = []
    request = ModelRequest(
        messages=[_user()],
        provider_call_sink=ProviderCallSink(record=attempts.append),
        overrides=RequestOverrides(transient_retries="caller"),
    )

    async def drain() -> None:
        async for event in built.provider.stream(request):
            events.append(event)  # noqa: PERF401 - the events before the raise are the subject

    with pytest.raises(error_type) as error:
        await drain()

    assert error.value.retry_after_seconds == 3
    assert [event.usage.tokens.input_tokens for event in events if isinstance(event, UsageReported)] == [42]
    model = ModelConfig(**_OPENAI_RESPONSES, pricing=ModelPricing(input=1, output=1))
    priced, unknown = price_provider_calls(attempts, model_prices(Config(models={"default": model})))
    [call] = priced
    assert (call.outcome, call.cost_usd, unknown) == ("failed", 0.000054, False)


_REASONING_ITEM = {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Rain is likely."}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(("events", "requests"), [(_text_events("")[:1], 5), (_text_events("Pack"), 1)])
async def test_responses_stream_without_completion_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    requests: int,
) -> None:
    """An early end is retried like a dropped connection only while nothing reached the caller."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*events))

    with pytest.raises(ProviderUnavailable, match="without completing the turn"):
        await _turn(built, ModelRequest(messages=[_user()]))

    assert len(built.requests) == requests


_SEARCH_CALL = {"id": "ws_1", "type": "web_search_call", "status": "in_progress", "action": {"type": "search"}}
_FUNCTION_CALL = {
    "id": "fc_1",
    "type": "function_call",
    "call_id": "call_1",
    "name": "get_weather",
    "arguments": "",
    "status": "in_progress",
}
_SERVER_ERROR = {"type": "error", "sequence_number": 8, "code": "server_error", "message": "boom", "param": None}


def _item_event(kind: str, item: dict[str, Any], *, output_index: float = 0) -> dict[str, Any]:
    return {"type": f"response.output_item.{kind}", "sequence_number": 1, "output_index": output_index, "item": item}


def _argument_delta(delta: str, *, output_index: float = 0, item_id: str = "fc_1") -> dict[str, Any]:
    return {
        "type": "response.function_call_arguments.delta",
        "sequence_number": 2,
        "item_id": item_id,
        "output_index": output_index,
        "delta": delta,
    }


@pytest.mark.asyncio
async def test_responses_cyber_policy_rolls_back_thinking_after_a_proposed_tool_call(tmp_path: Path) -> None:
    message = "This content was flagged for possible cybersecurity risk."
    failed = {
        "type": "response.failed",
        "sequence_number": 5,
        "response": _response("failed", error={"code": "cyber_policy", "message": message}),
    }
    built = _Built(
        tmp_path,
        _OPENAI_RESPONSES,
        _responses_reply(
            _text_events("")[0],
            {"type": "response.reasoning_summary_text.delta", "delta": "Abandoned thought."},
            _item_event("added", _FUNCTION_CALL),
            _item_event("done", {**_FUNCTION_CALL, "arguments": "{}", "status": "completed"}),
            failed,
        ),
    )
    request = ModelRequest(messages=[_user()])
    with pytest.raises(ModelSafeguardRefusal) as refused:
        await complete(built.adapter, request)
    assert str(refused.value) == message
    assert refused.value.provider_code == "cyber_policy"
    assert refused.value.usage.tokens.input_tokens == 42

    backup_path = tmp_path / "backup"
    backup_path.mkdir()
    backup = _Built(backup_path, _OPENAI_RESPONSES, _responses_reply(*_text_events("Fallback answer."), _completed()))
    provider = WrappedProvider(
        built.provider,
        partial(
            fallback_stream,
            model_name="responses",
            cooldown_key="responses:cyber-policy-test",
            chain=(ChainModel("backup", None, lambda: backup.provider, "responses:backup-test"),),
        ),
    )
    calls: list[ProviderCall] = []
    events = await drain(provider, replace(request, provider_call_sink=ProviderCallSink(record=calls.append)))
    assert [
        type(event)
        for event in events
        if isinstance(event, ReasoningDelta | ToolCallReady | ReasoningReset | TextDelta)
    ] == [
        ReasoningDelta,
        ToolCallReady,
        ReasoningReset,
        TextDelta,
    ]
    assert isinstance(turn := events[-1], TurnCompleted)
    assert turn.message.get_content_string() == "Fallback answer."
    assert turn.message.tool_calls is None
    assert [(call.outcome, call.tokens.input_tokens) for call in calls if call.tokens] == [
        ("failed", 42),
        ("completed", 42),
    ]
    assert len(built.requests) == 2  # Bare call and configured call, neither retried.


def test_responses_tool_call_accepts_integral_float_output_index() -> None:
    stream = ResponsesStream("openai", None, False, None, "")
    arguments = '{"city": "Paris"}'
    finished = {**_FUNCTION_CALL, "arguments": arguments, "status": "completed"}

    assert stream.add(_item_event("added", _FUNCTION_CALL, output_index=0.0)) == [StreamProgress(produced_work=True)]
    assert stream.add(_argument_delta("stray", output_index=0.5)) == []
    assert stream.add(_argument_delta(arguments, output_index=0.0)) == [
        StreamProgress(produced_work=True, tool_args=arguments, tool_call_key="fc_1"),
    ]
    [ready] = stream.add(_item_event("done", finished, output_index=0.0))
    assert isinstance(ready, ToolCallReady)
    assert ready.call["function"]["arguments"] == arguments

    assert stream.add(_completed()) == []
    parts = stream.finish()
    assert parts.tool_calls == [ready.call]
    assert parts.provider_data[RESPONSE_OUTPUT_KEY] == [finished]


@pytest.mark.asyncio
async def test_responses_stream_emits_only_new_tool_arguments_and_assembles_them_exactly(tmp_path: Path) -> None:
    opening, *deltas = ('{"city": ', '"Pa', 'ris"}')
    finished = {**_FUNCTION_CALL, "arguments": '{"city": "Paris"}', "status": "completed"}
    reply = _responses_reply(
        _text_events("")[0],
        _item_event("added", {**_FUNCTION_CALL, "arguments": opening}),
        *map(_argument_delta, deltas),
        _item_event("done", finished),
        _completed([finished]),
    )
    built = _Built(tmp_path, _OPENAI_RESPONSES, reply)

    events = await drain(built.provider, ModelRequest(messages=[_user()]))

    assert [event for event in events if isinstance(event, StreamProgress) and event.tool_args] == [
        StreamProgress(produced_work=True, tool_args=part, tool_call_key="fc_1") for part in [opening, *deltas]
    ]
    [ready] = [event.call for event in events if isinstance(event, ToolCallReady)]
    assert ready["function"]["arguments"] == '{"city": "Paris"}'
    assert completed(events).message.tool_calls == [ready]


@pytest.mark.asyncio
@pytest.mark.parametrize("second_done", [True, False], ids=["out-of-order-done", "terminal-only"])
@pytest.mark.parametrize("item_ids", [True, False], ids=["item-ids", "index-fallback"])
async def test_responses_stream_keeps_interleaved_tool_arguments_separate(
    tmp_path: Path,
    *,
    second_done: bool,
    item_ids: bool,
) -> None:
    # The repeated deltas would fill a guard window only if the two calls shared a tail.
    spaces = " " * 8_192
    opening = '{"city": '
    first = {**_FUNCTION_CALL, "id": "fc_1" if item_ids else None, "arguments": opening}
    second = {**first, "id": "fc_2" if item_ids else None, "call_id": "call_2"}
    finished = [
        {**first, "arguments": opening + spaces + '"Paris"}', "status": "completed"},
        {**second, "arguments": opening + spaces + '"Rome"}', "status": "completed"},
    ]
    reply = _responses_reply(
        _text_events("")[0],
        _item_event("added", first),
        _item_event("added", second, output_index=1),
        _argument_delta(spaces),
        _argument_delta(spaces, output_index=1, item_id="fc_2"),
        _argument_delta('"Rome"}', output_index=1, item_id="fc_2"),
        *([_item_event("done", finished[1], output_index=1)] if second_done else []),
        _argument_delta('"Paris"}'),
        _completed(finished),
    )
    built = _Built(tmp_path, _OPENAI_RESPONSES, reply)

    events = await drain(built.provider, ModelRequest(messages=[_user()]))

    progress = [
        (event.tool_call_key, event.tool_args)
        for event in events
        if isinstance(event, StreamProgress) and event.tool_args
    ]
    first_key, second_key = ("fc_1", "fc_2") if item_ids else (0, 1)
    assert progress == [
        (first_key, opening),
        (second_key, opening),
        (first_key, spaces),
        (second_key, spaces),
        (second_key, '"Rome"}'),
        (first_key, '"Paris"}'),
    ]
    ready = [event.call for event in events if isinstance(event, ToolCallReady)]
    assert [(call["call_id"], call["function"]["arguments"]) for call in ready] == [
        (item["call_id"], item["arguments"]) for item in (finished[::-1] if second_done else finished)
    ]
    assert completed(events).message.tool_calls == (ready[::-1] if second_done else ready)
    assert len(built.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "drop_connection", "requests", "unmetered_work"),
    [
        ([_text_events("")[0], _SERVER_ERROR], False, 5, False),
        (
            [
                _text_events("")[0],
                _item_event("added", _SEARCH_CALL),
                _item_event("done", {**_SEARCH_CALL, "status": "completed"}),
                _SERVER_ERROR,
            ],
            False,
            1,
            True,
        ),
        ([_text_events("")[0], _item_event("added", _FUNCTION_CALL), _argument_delta('{"city"')], True, 5, True),
        (
            [_text_events("")[0], _item_event("added", _FUNCTION_CALL), _argument_delta('{"city"'), _SERVER_ERROR],
            False,
            5,
            True,
        ),
        (
            [
                _text_events("")[0],
                _item_event("added", _REASONING_ITEM),
                _item_event("done", _REASONING_ITEM),
                _SERVER_ERROR,
            ],
            False,
            5,
            True,
        ),
    ],
    ids=[
        "before-output",
        "hosted-tool-then-error-event",
        "function-call-then-dropped-connection",
        "function-call-arguments-then-error-event",
        "finished-reasoning-then-error-event",
    ],
)
async def test_responses_failure_is_final_once_a_hosted_tool_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, Any]],
    drop_connection: bool,
    requests: int,
    unmetered_work: bool,
) -> None:
    """A retry after a hosted tool started could run the tool again, so the failure stands.

    A function call still streaming its arguments is the model's unfinished output, which a retry writes again.
    """
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    reply = {**_responses_reply(*events), "drop_connection": drop_connection}
    built = _Built(tmp_path, _OPENAI_RESPONSES, reply)
    attempts: list[ProviderCall] = []
    request = ModelRequest(messages=[_user()], provider_call_sink=ProviderCallSink(record=attempts.append))

    with pytest.raises(ProviderUnavailable):
        await _turn(built, request)

    assert len(built.requests) == len(attempts) == requests
    outcome = "interrupted" if drop_connection else "failed"
    assert {(call.outcome, call.tokens, call.time_to_first_token_ms, call.cost_unknown) for call in attempts} == {
        (outcome, None, None, unmetered_work),
    }
    model = ModelConfig(**_OPENAI_RESPONSES, pricing=ModelPricing(input=1, output=2))
    usage = project_turn_usage(
        RunRecord(run_id="run", model_name="default", provider_calls=attempts),
        Config(models={"default": model}),
        scope="own_run",
    )
    assert usage.cost_unknown is unmetered_work
    assert usage.cost_usd is None
    assert usage.ledger_cost_usd == (None if unmetered_work else 0.0)
    assert all(call.cost_unknown is unmetered_work for call in usage.provider_calls)


_IDLE_LIMIT_SECONDS = 0.5
# Each pause stays far below the idle limit while the whole stream outlasts it.
_EVENT_PAUSE_SECONDS = 0.04
_SILENT_EVENTS = 25


def _chat_tool_argument_stream() -> dict[str, Any]:
    opening = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}
    pieces = [_chunk({"tool_calls": [{"index": 0, "function": {"arguments": "x"}}]}) for _ in range(_SILENT_EVENTS)]
    return _chat_reply(_chunk({"tool_calls": [opening]}), *pieces, _chunk({}, finish_reason="tool_calls"))


def _responses_hosted_tool_stream() -> dict[str, Any]:
    searching = {
        "type": "response.web_search_call.searching",
        "sequence_number": 2,
        "item_id": "ws_1",
        "output_index": 0,
    }
    return _responses_reply(
        _text_events("")[0],
        _item_event("added", _SEARCH_CALL),
        *[searching] * _SILENT_EVENTS,
        _item_event("done", {**_SEARCH_CALL, "status": "completed"}),
        _completed(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "reply", "stop_reason"),
    [
        (_OPENAI_CHAT, _chat_tool_argument_stream(), "tool_use"),
        (_OPENAI_RESPONSES, _responses_hosted_tool_stream(), "end"),
    ],
    ids=["chat-tool-arguments", "responses-hosted-tool"],
)
async def test_provider_events_without_output_keep_a_stream_inside_the_idle_limit(
    tmp_path: Path,
    model_config: dict[str, Any],
    reply: dict[str, Any],
    stop_reason: str,
) -> None:
    """The idle limit measures the gap between provider events, including those that carry no output."""
    paced = {**reply, "pause_seconds": _EVENT_PAUSE_SECONDS}
    built = _Built(tmp_path, model_config, paced, idle_timeout_seconds=_IDLE_LIMIT_SECONDS)

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    assert (turn.stop_reason, len(built.requests)) == (stop_reason, 1)


@pytest.mark.asyncio
async def test_native_compaction_replays_without_storage_and_records_its_route(tmp_path: Path) -> None:
    output = [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Pack", "annotations": []}],
        },
    ]
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*_text_events("Pack"), _completed(output)))
    native = NativeCompactionReplay(route="route-1", threshold=50_000)

    turn = await _turn(built, ModelRequest(messages=[_user()], native_compaction=native))

    body = built.body()
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["context_management"] == [{"type": "compaction", "compact_threshold": 50_000}]
    assert turn.message.meta.native_compaction == {
        "route": "route-1",
        "threshold": 50_000,
        "checkpoint_prefix": False,
    }
    assert turn.message.provider_data["mindroom_response_stored"] is False


_UNSTORED_OUTPUT = [
    {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "opaque"},
    {"id": "cmp_1", "type": "compaction", "encrypted_content": "checkpoint"},
    {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Pack", "annotations": []}],
    },
]


@pytest.mark.parametrize(
    "item",
    [
        {
            "id": "mcp_1",
            "type": "mcp_list_tools",
            "server_label": "catalog",
            "error": None,
            "tools": [{"name": "lookup", "description": None, "input_schema": {"default": None}}],
        },
        {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": None},
        {"type": "function_call", "name": "lookup"},
        {"type": "future_item", "payload": {"value": None}},
    ],
)
def test_responses_replay_item_matches_sdk_dump(item: dict[str, Any]) -> None:
    sdk_item = openai._models.construct_type(type_=ResponseOutputItem, value=item)
    assert isinstance(sdk_item, BaseModel)

    replay = _replay_item(item)
    assert replay == sdk_item.model_dump(mode="json", exclude_none=True)
    if item["type"] == "mcp_list_tools":
        assert replay["tools"] == [{"name": "lookup", "input_schema": {"default": None}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("store", [True, False], ids=["stored", "unstored"])
@pytest.mark.parametrize("listed", [True, False], ids=["listed-by-the-ended-response", "only-streamed"])
async def test_a_response_keeps_its_output_for_replay_without_its_compaction_item(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    listed: bool,
    store: bool,
) -> None:
    """A reply keeps its output for replay, from the ended response or, when that lists none, its stream.

    It does on every route, whatever the route stores, and the compaction item stays out of that output.
    """
    normalize = Mock(wraps=_replay_item)
    monkeypatch.setattr(responses_wire, "_replay_item", normalize)
    done = [
        {
            "type": "response.output_item.done",
            "output_index": index,
            "item": {**item, "id": "streamed"} if listed else item,
        }
        for index, item in reversed(list(enumerate(_UNSTORED_OUTPUT)))
    ]
    ended = _completed(_UNSTORED_OUTPUT if listed else None)
    reply = _responses_reply(*_text_events("Pack"), *done, ended)
    built = _Built(tmp_path, {**_OPENAI_RESPONSES, "extra_kwargs": {"store": store}}, reply)

    turn = await _turn(built, ModelRequest(messages=[_user()]))

    reasoning, _compaction, message = _UNSTORED_OUTPUT
    assert turn.message.provider_data[RESPONSE_OUTPUT_KEY] == [reasoning, message]
    assert [call.args[0] for call in normalize.call_args_list] == _UNSTORED_OUTPUT


def test_responses_native_compaction_settings_match_the_claude_contract(tmp_path: Path) -> None:
    """The Responses adapter answers the history planner like the Claude one: a route hash, or None without support."""
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(_completed()))
    adapter = built.adapter
    assert isinstance(adapter, ResponsesAdapter)

    settings = adapter.native_compaction_settings(threshold=60_000, history_generation="gen-2", allow_authored=False)

    assert settings == NativeCompactionReplay(
        route=native_compaction_route(
            provider="OpenAI",
            model_id="gpt-6-astra",
            endpoint="https://api.openai.com/v1",
            history_generation="gen-2",
        ),
        threshold=60_000,
    )
    assert adapter.native_compaction_settings(threshold=None, history_generation="", allow_authored=True) is None
    (tmp_path / "proxy").mkdir()
    proxied = _Built(
        tmp_path / "proxy",
        {**_OPENAI_RESPONSES, "extra_kwargs": {"base_url": "https://proxy.example/v1"}},
        _responses_reply(_completed()),
    ).adapter
    assert isinstance(proxied, ResponsesAdapter)
    assert proxied.native_compaction_settings(threshold=60_000, history_generation="", allow_authored=False) is None


_OPENROUTER_RESPONSES = {
    "provider": "openai",
    "api": "responses",
    "id": "openai/gpt-6.2-sol",
    "api_key": "or-test-key",
    "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1"},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_source", "effort"),
    [
        ("environment", {"extra_kwargs": {"reasoning_effort": "low"}}),
        ("credentials", {"reasoning": {"levels": ["low", "high"], "default": "low"}}),
    ],
    ids=["env-and-effort", "saved-key-and-level"],
)
async def test_openrouter_provider_responses_sends_low_effort(
    tmp_path: Path,
    key_source: str,
    effort: dict[str, Any],
) -> None:
    model_data = {"provider": "openrouter", "api": "responses", "id": "openai/gpt-6.2-sol", **effort}
    config = Config.model_validate({"models": {"default": model_data}})
    key = "test-openrouter-key"
    runtime = _runtime(tmp_path, OPENROUTER_API_KEY=key) if key_source == "environment" else _runtime(tmp_path)
    paths = runtime.runtime_paths
    if key_source == "credentials":
        get_runtime_shared_credentials_manager(paths).save_credentials("openrouter", {"api_key": key})
    check_extra_kwargs(config.models["default"], paths)
    model = configured_model(config, paths, "default")
    assert accepted_extra_kwargs(model, paths) == accepted_extra_kwargs(ModelConfig(**_OPENROUTER_RESPONSES), paths)
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(_responses_reply(*_text_events("Ready"), _completed()))

    async with httpx2.AsyncClient(transport=httpx2_transport(respond)) as client:
        adapter = build_provider(model, replace(runtime, http_client=client))
        assert isinstance(adapter, ResponsesAdapter)
        assert adapter.capabilities.native_compaction is True
        assert adapter.capabilities.sticky_replay_recovery is not None
        assert adapter.capabilities.replay_reset_scope == "OpenRouter:openai/gpt-6.2-sol:https://openrouter.ai/api/v1"
        assert adapter.capabilities.omitted_media == frozenset({"audio"})
        assert adapter.capabilities.native_tool_search is False
        await complete(adapter, ModelRequest(messages=[_user()]))

    assert str(sent[0].url) == "https://openrouter.ai/api/v1/responses"
    assert sent[0].headers["authorization"] == f"Bearer {key}"
    body = json.loads(sent[0].content)
    assert body["store"] is False
    assert body["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    ("model_id", "base_url", "extra_kwargs", "expected"),
    [
        ("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", {}, True),
        ("openai/gpt-5.4", "https://openrouter.ai/api/v1", {}, True),
        ("openai/gpt-5.3-codex", "https://openrouter.ai/api/v1", {}, True),
        ("anthropic/claude-opus-5.6", "https://openrouter.ai/api/v1", {}, False),
        ("anthropic/gpt-6.2-sol", "https://openrouter.ai/api/v1", {}, False),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"extra_body": {"provider": {"order": ["openai"], "allow_fallbacks": False}}},
            True,
        ),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"request_params": {"extra_body": {"provider": {"order": ["openai"]}}}},
            True,
        ),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"request_params": {"extra_body": {"provider": {"only": ["openai"]}}}},
            True,
        ),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"extra_body": {"models": ["openai/gpt-6.2-sol"]}},
            False,
        ),
        ("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", {"request_params": {"route": "fallback"}}, False),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"request_params": {"extra_body": {"model": "anthropic/claude-opus-5.6"}}},
            False,
        ),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"extra_body": {"model": "openai/gpt-6.2-sol"}},
            False,
        ),
        ("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", {"extra_body": {"preset": "@preset/fast"}}, False),
        ("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", {"request_params": {"preset": "@preset/fast"}}, False),
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {"request_params": {"extra_body": {"preset": "@preset/fast"}}},
            False,
        ),
        ("openai/gpt-6.2-sol@preset/fast", "https://openrouter.ai/api/v1", {}, False),
        ("@preset/fast", "https://openrouter.ai/api/v1", {}, False),
        ("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", {"store": True}, False),
        ("openai/gpt-6.2-sol", "https://api.openai.com/v1", {}, False),
        ("gpt-6.2-sol", "https://api.openai.com/v1", {}, True),
        ("gpt-5.5", "https://api.openai.com/v1", {}, False),
        ("gpt-5.6", "https://api.openai.com/v1", {}, False),
        ("openai/gpt-7", "https://openrouter.ai/api/v1", {}, True),
        # ``request_params.extra_body`` replaces ``extra_body``, so its ``models`` is never sent and cannot reroute.
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {
                "extra_body": {"models": ["anthropic/claude-opus-5.6"]},
                "request_params": {"extra_body": {"provider": {"order": ["openai"]}}},
            },
            True,
        ),
        # An authored replay policy that is replaced does not reach the SDK.
        (
            "openai/gpt-6.2-sol",
            "https://openrouter.ai/api/v1",
            {
                "extra_body": {"background": True},
                "request_params": {"extra_body": {"provider": {"order": ["openai"]}}},
            },
            True,
        ),
        # As on main, the ``openai`` route stays eligible at the Codex endpoint.
        ("gpt-6.2-sol", CODEX_BASE_URL, {}, True),
    ],
)
def test_openrouter_responses_native_compaction_eligibility(
    tmp_path: Path,
    model_id: str,
    base_url: str,
    extra_kwargs: dict[str, Any],
    *,
    expected: bool,
) -> None:
    runtime = _runtime(tmp_path)
    adapter = build_provider(
        ModelConfig(
            provider="openai",
            api="responses",
            id=model_id,
            api_key="or-test-key",
            extra_kwargs={"base_url": base_url, **extra_kwargs},
        ),
        runtime,
    )

    assert isinstance(adapter, ResponsesAdapter)
    assert adapter.capabilities.native_compaction is expected
    if base_url == "https://openrouter.ai/api/v1":
        assert adapter.capabilities.native_tool_search is False
        assert adapter.wire.explicit_breakpoint is False
    if model_id.endswith("gpt-6.2-sol"):
        assert adapter.capabilities.provider_default_sampling is True


@pytest.mark.parametrize(
    ("model_id", "base_url", "expected"),
    [
        ("openai/gpt-6.2-sol", "https://openrouter.ai/api/v1", False),
        # The endpoint decides, not the id: a bare eligible id at OpenRouter stays off on the Codex route.
        ("gpt-6.2-sol", "https://openrouter.ai/api/v1", False),
        # As on main, the Codex route stays eligible at OpenAI's endpoint.
        ("gpt-6.2-sol", "https://api.openai.com/v1", True),
    ],
)
def test_codex_native_compaction_follows_the_endpoint_and_never_recovers_sticky_replay(
    tmp_path: Path,
    model_id: str,
    base_url: str,
    *,
    expected: bool,
) -> None:
    runtime = _runtime(tmp_path)
    adapter = build_provider(
        ModelConfig(provider="codex", id=model_id, extra_kwargs={"base_url": base_url}),
        runtime,
    )

    assert isinstance(adapter, ResponsesAdapter)
    assert adapter.capabilities.native_compaction is expected
    assert adapter.capabilities.sticky_replay_recovery is None
    assert adapter.capabilities.replay_reset_scope is None


@pytest.mark.asyncio
async def test_openrouter_responses_native_compaction_wire_send(tmp_path: Path) -> None:
    output = [
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Pack", "annotations": []}],
        },
    ]
    config = {
        **_OPENROUTER_RESPONSES,
        "extra_kwargs": {
            "base_url": "https://openrouter.ai/api/v1",
            "request_params": {"extra_body": {"provider": {"order": ["openai"], "allow_fallbacks": False}}},
        },
    }
    built = _Built(tmp_path, config, _responses_reply(*_text_events("Pack"), _completed(output)))
    assert isinstance(built.adapter, ResponsesAdapter)
    native = built.adapter.native_compaction_settings(threshold=50_000, history_generation="g1", allow_authored=False)
    assert native is not None

    turn = await _turn(built, ModelRequest(messages=[_user()], native_compaction=native))

    body = built.body()
    assert str(built.requests[0].url) == "https://openrouter.ai/api/v1/responses"
    assert built.requests[0].headers["authorization"] == "Bearer or-test-key"
    assert body["model"] == "openai/gpt-6.2-sol"
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["context_management"] == [{"type": "compaction", "compact_threshold": 50_000}]
    assert body["provider"] == {"order": ["openai"], "allow_fallbacks": False}
    assert isinstance(turn.message.meta.native_compaction, dict)
    assert turn.message.meta.native_compaction["route"] == native.route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_kwargs", "compacts"),
    [({}, True), ({"request_params": {"extra_body": {"models": ["openai/gpt-6.2-sol"]}}}, False)],
    ids=["documented-config", "rerouting-field"],
)
async def test_openrouter_responses_never_sends_an_unset_store_as_true(
    tmp_path: Path,
    extra_kwargs: dict[str, Any],
    *,
    compacts: bool,
) -> None:
    """OpenRouter rejects ``store: true``, so every request of the route goes unstored, native compaction or not."""
    config = {**_OPENROUTER_RESPONSES, "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1", **extra_kwargs}}
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(_responses_reply(*_text_events("Pack"), _completed()))

    adapter = openai_family_adapter(config, tmp_path, respond)
    assert isinstance(adapter, ResponsesAdapter)
    provider = pipeline_provider(adapter)
    native = adapter.native_compaction_settings(threshold=50_000, history_generation="g1", allow_authored=False)
    assert (native is not None) is compacts

    # A reply with native compaction where the route has it, one without, and MindRoom's own summary call.
    await complete(provider, ModelRequest(messages=[_user()], native_compaction=native))
    await complete(provider, ModelRequest(messages=[_user()]))
    summary = await generate_compaction_summary(
        model=provider,
        summary_input="Conversation",
        summary_prompt="Summarize",
        timeout_seconds=10,
        on_usage=None,
    )

    bodies = [json.loads(request.content) for request in sent]
    assert summary == "Pack"
    assert [body["store"] for body in bodies] == [False, False, False]
    assert [body["include"] for body in bodies] == [["reasoning.encrypted_content"]] * 3
    assert ["context_management" in body for body in bodies] == [compacts, False, False]
    assert all("previous_response_id" not in body for body in bodies)


def test_openrouter_responses_keeps_an_authored_store_and_other_routes_keep_their_default(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)

    def store(config: dict[str, Any]) -> bool | None:
        adapter = build_provider(ModelConfig(**config), runtime)
        assert isinstance(adapter, ResponsesAdapter)
        return adapter.wire.store

    openrouter = {"base_url": "https://openrouter.ai/api/v1"}
    assert store(_OPENROUTER_RESPONSES) is False
    assert store({**_OPENROUTER_RESPONSES, "extra_kwargs": {**openrouter, "store": True}}) is True
    assert store({**_OPENROUTER_RESPONSES, "extra_kwargs": {**openrouter, "request_params": {"store": True}}}) is True
    assert store(_OPENAI_RESPONSES) is None
    assert store({"provider": "codex", "id": "gpt-6.2-sol"}) is False


_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
)
_STICKY_400_BODY = {
    "error": {
        "message": (
            "Your request contains encrypted reasoning or compaction content that can only be processed by the "
            "provider that created it (azure), but your request's provider.order preference with allow_fallbacks "
            "disabled excludes that provider. Allow azure or start a new conversation without the encrypted items."
        ),
        "code": 400,
    },
}
_UPSTREAM_429_BODY = {
    "error": {
        "message": "openai/gpt-6.2-sol is temporarily rate-limited upstream. Please retry shortly.",
        "code": 429,
    },
}


def _openrouter_route(
    tmp_path: Path,
    *replies: dict[str, Any],
    config: dict[str, Any] = _OPENROUTER_RESPONSES,
) -> tuple[ResponsesAdapter, ModelProvider, NativeCompactionReplay, list[httpx2.Request]]:
    """Return an OpenRouter Responses route, in its pipeline, with its native settings and the requests it sends.

    The wire answers with ``replies`` in turn, and with the last one from then on.
    """
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(replies[min(len(sent), len(replies)) - 1])

    adapter = openai_family_adapter(config, tmp_path, respond)
    assert isinstance(adapter, ResponsesAdapter)
    native = adapter.native_compaction_settings(threshold=50_000, history_generation="g1", allow_authored=False)
    assert native is not None
    return adapter, pipeline_provider(adapter), native, sent


def _encrypted_history(native: NativeCompactionReplay) -> list[Message]:
    """Return stored history with an earlier turn, a compacted checkpoint turn, and an encrypted-reasoning turn."""
    checkpoint_output = [
        {"id": "rs_old", "type": "reasoning", "summary": [], "encrypted_content": "enc-reason-azure-1"},
        {
            "id": "msg_old",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Compacted answer", "annotations": []}],
        },
    ]
    tail_call = {
        "id": "fc_lookup",
        "call_id": "call_lookup",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    tail_output = [
        {"id": "rs_tail", "type": "reasoning", "summary": [], "encrypted_content": "enc-reason-azure-2"},
        {
            "id": "fc_lookup",
            "type": "function_call",
            "call_id": "call_lookup",
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
            "status": "completed",
        },
    ]
    return [
        Message(role="user", content="Earliest question before compaction"),
        Message(role="assistant", content="Earliest answer before compaction"),
        Message(role="user", content="Question that triggered compaction"),
        Message(
            role="assistant",
            content="Compacted answer",
            provider_data={
                "response_id": "resp_cmp",
                "mindroom_response_stored": False,
                RESPONSE_OUTPUT_KEY: checkpoint_output,
            },
            meta=MessageMeta(
                native_compaction={
                    "route": native.route,
                    "threshold": native.threshold,
                    "checkpoint_prefix": True,
                    "items": [
                        {"id": "cmp_azure", "type": "compaction", "encrypted_content": "enc-compaction-azure"},
                        checkpoint_output[1],
                    ],
                },
            ),
        ),
        Message(role="user", content="Check Paris weather"),
        Message(
            role="assistant",
            content=None,
            tool_calls=[tail_call],
            provider_data={
                "response_id": "resp_tail",
                "mindroom_response_stored": False,
                RESPONSE_OUTPUT_KEY: tail_output,
            },
            meta=MessageMeta(
                native_compaction={
                    "route": native.route,
                    "threshold": native.threshold,
                    "checkpoint_prefix": True,
                },
            ),
        ),
        Message(role="tool", tool_call_id="fc_lookup", content="Sunny, 20C"),
        Message(role="user", content="Next question after provider change"),
    ]


@pytest.mark.asyncio
async def test_openrouter_responses_on_demand_appends_only_a_trigger_and_replays_or_strips_after_checkpoint(
    tmp_path: Path,
) -> None:
    """The native idle call changes no warm prefix fields; sticky recovery still sends canonical history."""
    item = {"type": "compaction", "id": "cmp_after", "encrypted_content": "opaque-content"}
    finished = _responses_reply(*_text_events("Done"), _completed())
    adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        finished,
        _responses_reply(_completed([{**item, "created_by": "server"}])),
        _json_reply(_STICKY_400_BODY, status=400),
        finished,
    )
    base = ModelRequest(
        messages=[
            Message(role="system", content="Keep the system instructions."),
            _user(),
            Message(role="assistant", content="Preserve the original answer."),
        ],
        tools=[ToolSpec(name="lookup", description="Lookup", parameters={"type": "object"}, strict=None)],
        native_compaction=native,
    )
    compact = replace(base, compact_on_demand=True)
    assert adapter.capabilities.native_compaction_on_demand
    assert not adapter.capabilities.native_compaction_client_triggered
    assert adapter.context_key(compact) == adapter.context_key(base)
    await complete(provider, base)
    turn = await complete(provider, compact)
    first, second = (json.loads(request.content) for request in sent)
    assert second == {**first, "input": [*first["input"], {"type": "compaction_trigger"}]}
    assert checkpoint_items(turn.message, native.route) == [item]

    anchor = replace(
        base.messages[-1],
        provider_data={AFTER_CHECKPOINT_KEY: {"route": native.route, "basis": "verified-basis", "items": [item]}},
    )
    await complete(provider, replace(base, messages=[*base.messages[:-1], anchor, _user("Follow-up")]))
    replayed, recovered = (json.loads(request.content)["input"] for request in sent[2:])
    assert item in replayed
    assert "Preserve the original answer." not in json.dumps(replayed)
    assert {"role": "assistant", "content": "Preserve the original answer."} in recovered
    assert not any(entry.get("type") == "compaction" for entry in recovered)


@pytest.mark.asyncio
async def test_openrouter_responses_recovers_once_from_sticky_400_and_stores_new_checkpoint(tmp_path: Path) -> None:
    new_output = [
        {"id": "cmp_openai", "type": "compaction", "encrypted_content": "enc-compaction-openai"},
        {"id": "rs_openai", "type": "reasoning", "summary": [], "encrypted_content": "enc-reason-openai"},
        {
            "id": "msg_new",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Recovered", "annotations": []}],
        },
    ]
    replies = [
        _json_reply(_STICKY_400_BODY, status=400),
        _responses_reply(*_text_events("Recovered"), _completed(new_output)),
    ]
    _adapter, provider, native, sent = _openrouter_route(tmp_path, *replies)
    messages = _encrypted_history(native)
    original_snapshot = deepcopy(messages)

    with capture_logs() as logs:
        turn = await complete(provider, ModelRequest(messages=messages, native_compaction=native))

    assert (turn.content, len(sent)) == ("Recovered", 2)
    first_body, second_body = json.loads(sent[0].content), json.loads(sent[1].content)
    # First attempt sent the compaction checkpoint and encrypted reasoning.
    assert any(item.get("type") == "compaction" for item in first_body["input"])
    assert "enc-compaction-azure" in json.dumps(first_body["input"])
    assert "enc-reason-azure-2" in json.dumps(first_body["input"])
    # Second attempt drops all compaction items and encrypted_content and replays the full stored history.
    second_input = second_body["input"]
    second_json = json.dumps(second_input)
    assert not any(item.get("type") == "compaction" for item in second_input)
    assert "encrypted_content" not in second_json
    assert "rs_" not in second_json
    assert "fc_" not in second_json
    # The whole stored history goes in order: each answer's text, then the call, then its result.
    assert second_input == [
        {"role": "user", "content": "Earliest question before compaction"},
        {"role": "assistant", "content": "Earliest answer before compaction"},
        {"role": "user", "content": "Question that triggered compaction"},
        {"role": "assistant", "content": "Compacted answer"},
        {"role": "user", "content": "Check Paris weather"},
        {
            "type": "function_call",
            "call_id": "call_lookup",
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
            "status": "completed",
        },
        {"type": "function_call_output", "call_id": "call_lookup", "output": "Sunny, 20C"},
        {"role": "user", "content": "Next question after provider change"},
    ]
    assert second_body["store"] is False
    assert second_body["include"] == ["reasoning.encrypted_content"]
    assert second_body["context_management"] == [{"type": "compaction", "compact_threshold": 50_000}]
    # New checkpoint and reasoning are stored normally; original messages were not mutated.
    assert isinstance(turn.message.meta.native_compaction, dict)
    assert turn.message.meta.native_compaction["items"][0]["encrypted_content"] == ("enc-compaction-openai")
    assert turn.message.provider_data[RESPONSE_OUTPUT_KEY][0]["encrypted_content"] == "enc-reason-openai"
    assert messages == original_snapshot
    assert any(
        entry.get("log_level") == "warning" and "provider-encrypted replay state" in str(entry.get("event"))
        for entry in logs
    )


@pytest.mark.asyncio
async def test_openrouter_responses_recovers_from_a_sticky_rejection_sent_as_a_stream_error(tmp_path: Path) -> None:
    """A rejection that arrives as the stream's error event has no HTTP status, only the event's code."""
    rejection = {
        "type": "error",
        "sequence_number": 1,
        "code": "400",
        "message": _STICKY_400_BODY["error"]["message"],
        "param": None,
    }
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _responses_reply(_text_events("")[0], rejection),
        _responses_reply(*_text_events("Recovered"), _completed()),
    )
    history = _encrypted_history(native)
    history[-1] = replace(history[-1], images=[Image(id="att_photo", content=_PNG, mime_type="image/png")])

    turn = await complete(provider, ModelRequest(messages=history, native_compaction=native))

    assert (turn.content, len(sent)) == ("Recovered", 2)
    inputs = [json.dumps(json.loads(request.content)["input"]) for request in sent]
    assert ["encrypted_content" in sent_input for sent_input in inputs] == [True, False]
    assert all("input_image" in sent_input for sent_input in inputs)


@pytest.mark.asyncio
async def test_openrouter_responses_sticky_400_retries_at_most_once(tmp_path: Path) -> None:
    _adapter, provider, native, sent = _openrouter_route(tmp_path, _json_reply(_STICKY_400_BODY, status=400))

    with pytest.raises(InvalidRequest, match="can only be processed by the provider that created it"):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert len(sent) == 2


@pytest.mark.asyncio
async def test_direct_openai_responses_does_not_retry_sticky_400(tmp_path: Path) -> None:
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _json_reply(_STICKY_400_BODY, status=400),
        config=_OPENAI_RESPONSES,
    )

    with pytest.raises(InvalidRequest, match="can only be processed by the provider that created it"):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert len(sent) == 1


@pytest.mark.asyncio
async def test_openrouter_responses_429_after_retries_recovers_only_when_encrypted_items_were_sent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    transient_attempts = 1 + retry_stage._MAX_TRANSIENT_RETRIES
    sent_encrypted: list[httpx2.Request] = []

    def respond_encrypted(request: httpx2.Request) -> httpx.Response:
        sent_encrypted.append(request)
        if len(sent_encrypted) <= transient_attempts:
            return encoded_response(_json_reply(_UPSTREAM_429_BODY, status=429))
        return encoded_response(_responses_reply(*_text_events("Fallback ok"), _completed()))

    (tmp_path / "encrypted").mkdir()
    adapter = openai_family_adapter(_OPENROUTER_RESPONSES, tmp_path / "encrypted", respond_encrypted)
    assert isinstance(adapter, ResponsesAdapter)
    provider = pipeline_provider(adapter)
    native = adapter.native_compaction_settings(threshold=50_000, history_generation="g1", allow_authored=False)
    assert native is not None

    turn = await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert (turn.content, len(sent_encrypted)) == ("Fallback ok", transient_attempts + 1)
    recovered_body = json.loads(sent_encrypted[-1].content)
    assert not any(item.get("type") == "compaction" for item in recovered_body["input"])
    assert "encrypted_content" not in json.dumps(recovered_body["input"])

    # A plain 429 on a fresh request (no encrypted items) stops after the normal transient retries.
    sent_fresh: list[httpx2.Request] = []

    def respond_fresh(request: httpx2.Request) -> httpx.Response:
        sent_fresh.append(request)
        return encoded_response(_json_reply(_UPSTREAM_429_BODY, status=429))

    (tmp_path / "fresh").mkdir()
    fresh_provider = pipeline_provider(openai_family_adapter(_OPENROUTER_RESPONSES, tmp_path / "fresh", respond_fresh))
    with pytest.raises(RateLimited):
        await complete(fresh_provider, ModelRequest(messages=[_user()], native_compaction=native))

    assert len(sent_fresh) == transient_attempts


@pytest.mark.asyncio
async def test_openrouter_responses_recovers_when_only_encrypted_reasoning_is_replayed(tmp_path: Path) -> None:
    replies = [
        _json_reply(_STICKY_400_BODY, status=400),
        _responses_reply(*_text_events("Rebuilt ok"), _completed()),
    ]
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        sent.append(request)
        return encoded_response(replies[len(sent) - 1])

    config = {**_OPENROUTER_RESPONSES, "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1", "store": False}}
    provider = pipeline_provider(openai_family_adapter(config, tmp_path, respond))
    messages = [
        Message(role="user", content="First question"),
        Message(
            role="assistant",
            content="First answer",
            provider_data={
                "mindroom_response_stored": False,
                RESPONSE_OUTPUT_KEY: [
                    {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "enc-reason-azure"},
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "First answer", "annotations": []}],
                    },
                ],
            },
        ),
        Message(role="user", content="Second question"),
    ]

    turn = await complete(provider, ModelRequest(messages=messages))

    assert (turn.content, len(sent)) == ("Rebuilt ok", 2)
    assert "enc-reason-azure" in json.dumps(json.loads(sent[0].content)["input"])
    assert "encrypted_content" not in json.dumps(json.loads(sent[1].content)["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize("with_replacement_checkpoint", [False, True], ids=["without-checkpoint", "with-checkpoint"])
async def test_openrouter_responses_recovery_boundary_persists_to_following_request(
    tmp_path: Path,
    *,
    with_replacement_checkpoint: bool,
) -> None:
    new_output = [
        *(
            [{"id": "cmp_openai", "type": "compaction", "encrypted_content": "enc-compaction-openai"}]
            if with_replacement_checkpoint
            else []
        ),
        {"id": "rs_openai", "type": "reasoning", "summary": [], "encrypted_content": "enc-reason-openai"},
        {
            "id": "msg_new",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Recovered", "annotations": []}],
        },
    ]
    replies = [
        _json_reply(_STICKY_400_BODY, status=400),
        _responses_reply(*_text_events("Recovered"), _completed(new_output)),
        _responses_reply(*_text_events("Next ok"), _completed()),
    ]
    _adapter, provider, native, sent = _openrouter_route(tmp_path, *replies)
    history = _encrypted_history(native)

    recovered = await complete(provider, ModelRequest(messages=history, native_compaction=native))
    follow_up_messages = [*history, recovered.message, Message(role="user", content="Follow-up after recovery")]
    follow_up = await complete(provider, ModelRequest(messages=follow_up_messages, native_compaction=native))

    assert (recovered.content, follow_up.content, len(sent)) == ("Recovered", "Next ok", 3)
    third_input = json.loads(sent[2].content)["input"]
    third_json = json.dumps(third_input)
    # Old upstream's checkpoint and reasoning never reappear on the following request.
    assert "enc-compaction-azure" not in third_json
    assert "enc-reason-azure" not in third_json
    if with_replacement_checkpoint:
        # New checkpoint supersedes the boundary and replaces earlier history.
        assert "enc-compaction-openai" in third_json
        assert "Earliest question before compaction" not in third_json
    else:
        # Without a replacement checkpoint, earlier turns stay rebuilt while the recovered turn replays normally.
        assert not any(item.get("type") == "compaction" for item in third_input)
        assert "Earliest question before compaction" in third_json
        assert "enc-reason-openai" in third_json


@pytest.mark.asyncio
async def test_openrouter_responses_request_after_recovery_is_sized_as_the_wire_sends_it(tmp_path: Path) -> None:
    """Without a replacement checkpoint the next request replays the whole history, which its size must cover.

    The answer after the old checkpoint reported the small request that checkpoint left, and the attachment before
    the checkpoint went unsent then; neither describes the request after the reset.
    """
    recovered_output = [
        {"id": "rs_openai", "type": "reasoning", "summary": [], "encrypted_content": "enc-reason-openai"},
        {
            "id": "msg_new",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Recovered", "annotations": []}],
        },
    ]
    replies = [
        _json_reply(_STICKY_400_BODY, status=400),
        _responses_reply(*_text_events("Recovered"), _completed(recovered_output)),
        _responses_reply(*_text_events("Next ok"), _completed()),
    ]
    adapter, provider, native, sent = _openrouter_route(tmp_path, *replies)
    history = _encrypted_history(native)
    early_text = "Earliest question before compaction. " + "The long trip notes go on. " * 4_000
    history[0] = replace(
        history[0],
        content=early_text,
        images=[Image(id="att_map", content=_PNG, mime_type="image/png")],
    )
    # The answer after the checkpoint anchors a request that still replays the checkpoint, at the size it reported.
    anchor = history[5]
    anchor.metrics = MessageMetrics(tokens=TokenCounts(input_tokens=150, output_tokens=5))
    anchor.meta = replace(anchor.meta, model=ModelProvenance(adapter.identity.id, adapter.identity.provider))
    stamp_request_identity(anchor, provider, ModelRequest(messages=history[:5], native_compaction=native))
    sizer = RequestSizer(provider, "openai")
    before = ModelRequest(messages=history, native_compaction=native)
    assert sizer.size(before).reported
    assert sizer.size(before).tokens < 1_000

    recovered = await complete(provider, before)
    follow_up = ModelRequest(
        messages=[*history, recovered.message, Message(role="user", content="Follow-up after recovery")],
        native_compaction=native,
    )
    size = sizer.size(follow_up)
    await complete(provider, follow_up)

    third_input = json.loads(sent[2].content)["input"]
    assert early_text in json.dumps(third_input)
    assert any(part.get("type") == "input_image" for part in third_input[0]["content"])
    assert not size.reported
    assert size.tokens >= count(adapter.token_counter, early_text)
    without_image = replace(follow_up, messages=[replace(history[0], images=[]), *follow_up.messages[1:]])
    # The recovered request prices the 1x1 PNG by its visual patch and small wire descriptor, not a flat allowance.
    assert 2 <= size.tokens - sizer.size(without_image).tokens < 100
    assert size.tokens == provider.request_tokens(follow_up)


@pytest.mark.asyncio
async def test_openrouter_responses_always_429_stops_at_single_stripped_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    transient_attempts = 1 + retry_stage._MAX_TRANSIENT_RETRIES
    _adapter, provider, native, sent = _openrouter_route(tmp_path, _json_reply(_UPSTREAM_429_BODY, status=429))

    with pytest.raises(RateLimited):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    # 5 encrypted attempts (initial + 4 transient retries) + 1 final stripped attempt = 6 total.
    assert len(sent) == transient_attempts + 1
    assert "encrypted_content" in json.dumps(json.loads(sent[0].content)["input"])
    assert "encrypted_content" not in json.dumps(json.loads(sent[-1].content)["input"])


_STREAM_429 = {
    "type": "error",
    "sequence_number": 1,
    "code": "429",
    "message": _UPSTREAM_429_BODY["error"]["message"],
    "param": None,
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transient",
    [
        _json_reply(_UPSTREAM_429_BODY, status=429),
        _json_reply({"error": {"message": "overloaded"}}, status=503),
        _responses_reply(_text_events("")[0], _STREAM_429),
    ],
    ids=["429", "503", "stream-429"],
)
async def test_openrouter_responses_stripped_resend_keeps_the_transient_retries_left(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    transient: dict[str, Any],
) -> None:
    """A rejection on the first attempt used no transient retry, so the resend retries a transient failure, stripped."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _json_reply(_STICKY_400_BODY, status=400),
        transient,
        transient,
        _responses_reply(*_text_events("Recovered"), _completed()),
    )

    turn = await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert (turn.content, len(sent)) == ("Recovered", 4)
    inputs = [json.dumps(json.loads(request.content)["input"]) for request in sent]
    assert ["encrypted_content" in sent_input for sent_input in inputs] == [True, False, False, False]
    assert inputs[1] == inputs[2] == inputs[3]
    assert turn.message.meta.encrypted_replay_reset == adapter.capabilities.replay_reset_scope


@pytest.mark.asyncio
async def test_openrouter_responses_stripped_resend_shares_one_transient_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resend gets no budget of its own: retries spent before the rejection are gone, and nothing strips twice."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    rate_limited = _json_reply(_UPSTREAM_429_BODY, status=429)
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        rate_limited,
        rate_limited,
        _json_reply(_STICKY_400_BODY, status=400),
        rate_limited,
    )

    with pytest.raises(RateLimited):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    # Two retries before the rejection leave the stripped resend two more: 3 encrypted sends, then 3 stripped.
    assert retry_stage._MAX_TRANSIENT_RETRIES == 4
    inputs = [json.dumps(json.loads(request.content)["input"]) for request in sent]
    assert ["encrypted_content" in sent_input for sent_input in inputs] == [True, True, True, False, False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_override", "recovers"),
    [
        ({"request_params": {"input": "authored override"}}, False),
        ({"extra_body": {"input": "authored override"}}, False),
        ({"request_params": {"extra_body": {"input": "authored override"}}}, False),
        # ``request_params.extra_body`` replaces ``extra_body``, so its ``input`` is never sent and the replay goes.
        (
            {
                "extra_body": {"input": "authored override"},
                "request_params": {"extra_body": {"provider": {"order": ["openai"]}}},
            },
            True,
        ),
    ],
    ids=["request_params", "extra_body", "request_params.extra_body", "shadowed-extra_body"],
)
async def test_openrouter_responses_only_an_effective_authored_input_skips_429_sticky_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra_override: dict[str, Any],
    *,
    recovers: bool,
) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    transient_attempts = 1 + retry_stage._MAX_TRANSIENT_RETRIES
    config = {
        **_OPENROUTER_RESPONSES,
        "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1", **extra_override},
    }
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _json_reply(_UPSTREAM_429_BODY, status=429),
        config=config,
    )

    with pytest.raises(RateLimited):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert len(sent) == transient_attempts + recovers
    if recovers:
        assert "encrypted_content" not in json.dumps(json.loads(sent[-1].content)["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "routing",
    [
        # With fallbacks off both listed upstreams stay eligible.
        {"order": ["openai", "azure"], "allow_fallbacks": False},
        {"only": ["openai", "azure"]},
        # One slug can cover several endpoints, so a single entry does not prove one endpoint created the items.
        {"only": ["openai"]},
    ],
    ids=["order-without-fallbacks", "only-two", "only-one"],
)
async def test_openrouter_responses_429_sticky_recovery_keeps_the_routing_preferences(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    routing: dict[str, Any],
) -> None:
    """Whatever the routing preferences, the one stripped resend goes, and goes with them unchanged."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    transient_attempts = 1 + retry_stage._MAX_TRANSIENT_RETRIES
    config = {
        **_OPENROUTER_RESPONSES,
        "extra_kwargs": {
            "base_url": "https://openrouter.ai/api/v1",
            "request_params": {"extra_body": {"provider": routing}},
        },
    }
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        *[_json_reply(_UPSTREAM_429_BODY, status=429)] * transient_attempts,
        _responses_reply(*_text_events("Other upstream ok"), _completed()),
        config=config,
    )

    turn = await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert (turn.content, len(sent)) == ("Other upstream ok", transient_attempts + 1)
    bodies = [json.loads(request.content) for request in sent]
    assert [body["provider"] for body in bodies] == [routing] * len(sent)
    assert all("encrypted_content" in json.dumps(body["input"]) for body in bodies[:-1])
    assert "encrypted_content" not in json.dumps(bodies[-1]["input"])


@pytest.mark.asyncio
async def test_openrouter_responses_sticky_400_recovers_under_a_single_upstream_pin(tmp_path: Path) -> None:
    """A rejection says another upstream created the items, so a pin to one upstream still resends without them."""
    config = {
        **_OPENROUTER_RESPONSES,
        "extra_kwargs": {
            "base_url": "https://openrouter.ai/api/v1",
            "request_params": {"extra_body": {"provider": {"only": ["openai"]}}},
        },
    }
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _json_reply(_STICKY_400_BODY, status=400),
        _responses_reply(*_text_events("Recovered"), _completed()),
        config=config,
    )

    turn = await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert (turn.content, len(sent)) == ("Recovered", 2)
    assert "encrypted_content" not in json.dumps(json.loads(sent[1].content)["input"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "message", "error_type"),
    [
        ("400", _STICKY_400_BODY["error"]["message"], InvalidRequest),
        ("429", _UPSTREAM_429_BODY["error"]["message"], RateLimited),
    ],
    ids=["sticky-400", "429"],
)
async def test_openrouter_responses_failure_after_output_is_sent_once(
    tmp_path: Path,
    code: str,
    message: str,
    error_type: type[ProviderError],
) -> None:
    """Text the caller already received commits the attempt, so its failure is neither retried nor recovered."""
    failure = {"type": "error", "sequence_number": 2, "code": code, "message": message, "param": None}
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _responses_reply(*_text_events("Partial answer"), failure),
    )

    with pytest.raises(error_type):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert len(sent) == 1


@pytest.mark.asyncio
async def test_openrouter_responses_sticky_400_twice_sends_twice_with_an_attachment(tmp_path: Path) -> None:
    """A sticky rejection is not a media rejection, so the media fallback never resends the request without media."""
    _adapter, provider, native, sent = _openrouter_route(tmp_path, _json_reply(_STICKY_400_BODY, status=400))
    history = _encrypted_history(native)
    history[-1] = replace(history[-1], images=[Image(id="att_photo", content=_PNG, mime_type="image/png")])

    with pytest.raises(InvalidRequest, match="can only be processed by the provider that created it"):
        await complete(provider, ModelRequest(messages=history, native_compaction=native))

    bodies = [json.loads(request.content) for request in sent]
    assert ["encrypted_content" in json.dumps(body["input"]) for body in bodies] == [True, False]
    assert all("input_image" in json.dumps(body["input"]) for body in bodies)


@pytest.mark.asyncio
async def test_openrouter_responses_media_fallback_after_recovery_stays_stripped(tmp_path: Path) -> None:
    """The one recovery spans the request: the media-free resend keeps the encrypted state out, in three sends."""
    replies = [
        _json_reply(_STICKY_400_BODY, status=400),
        _json_reply({"error": {"message": "This model does not support image input.", "code": 400}}, status=400),
        _responses_reply(*_text_events("Without the photo"), _completed()),
    ]
    adapter, provider, native, sent = _openrouter_route(tmp_path, *replies)
    history = _encrypted_history(native)
    history[-1] = replace(history[-1], images=[Image(id="att_photo", content=_PNG, mime_type="image/png")])

    turn = await complete(provider, ModelRequest(messages=history, native_compaction=native))

    assert (turn.content, len(sent)) == ("Without the photo", 3)
    inputs = [json.dumps(json.loads(request.content)["input"]) for request in sent]
    assert ["encrypted_content" in sent_input for sent_input in inputs] == [True, False, False]
    assert ["input_image" in sent_input for sent_input in inputs] == [True, True, False]
    assert _FALLBACK_MARKER in inputs[2]
    # The answer records the reset, so the next request keeps the old upstream's state out too.
    assert turn.message.meta.encrypted_replay_reset == adapter.capabilities.replay_reset_scope


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_failures", "sends", "recovers"),
    [
        # A rate limit used the budget up: one stripped send, and its media-free reissue gets no retry either.
        (1 + 4, 7, False),
        # A rejection on the first attempt used none: the media-free reissue retries with the whole budget.
        (0, 4, True),
    ],
    ids=["budget-used-up", "budget-unused"],
)
async def test_openrouter_responses_media_fallback_after_recovery_shares_the_transient_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    first_failures: int,
    sends: int,
    *,
    recovers: bool,
) -> None:
    """A stripped request the media fallback rewrites keeps the retries its request has left, not a fresh budget."""
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    assert retry_stage._MAX_TRANSIENT_RETRIES == 4
    rate_limited = _json_reply(_UPSTREAM_429_BODY, status=429)
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        *([rate_limited] * first_failures or [_json_reply(_STICKY_400_BODY, status=400)]),
        _json_reply({"error": {"message": "This model does not support image input.", "code": 400}}, status=400),
        rate_limited,
        *([_responses_reply(*_text_events("Without the photo"), _completed())] if recovers else []),
    )
    history = _encrypted_history(native)
    history[-1] = replace(history[-1], images=[Image(id="att_photo", content=_PNG, mime_type="image/png")])
    request = ModelRequest(messages=history, native_compaction=native)

    if recovers:
        assert (await complete(provider, request)).content == "Without the photo"
    else:
        with pytest.raises(RateLimited):
            await complete(provider, request)

    encrypted_sends = max(first_failures, 1)
    inputs = [json.dumps(json.loads(request.content)["input"]) for request in sent]
    assert len(sent) == sends
    assert ["encrypted_content" in sent_input for sent_input in inputs] == [True] * encrypted_sends + [False] * (
        sends - encrypted_sends
    )
    assert ["input_image" in sent_input for sent_input in inputs] == [True] * (encrypted_sends + 1) + [False] * (
        sends - encrypted_sends - 1
    )


@pytest.mark.asyncio
async def test_openrouter_responses_plain_non_sticky_400_is_not_retried(tmp_path: Path) -> None:
    _adapter, provider, native, sent = _openrouter_route(
        tmp_path,
        _json_reply({"error": {"message": "Invalid parameter: max_output_tokens", "code": 400}}, status=400),
    )

    with pytest.raises(InvalidRequest, match="Invalid parameter"):
        await complete(provider, ModelRequest(messages=_encrypted_history(native), native_compaction=native))

    assert len(sent) == 1


# --- Request settings -----------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("authored", "temperature"),
    [
        ({}, 0.2),
        ({"temperature": 0.5}, 0.2),
        ({"request_params": {"temperature": 0.7}}, 0.7),
        ({"extra_body": {"temperature": 0.9}}, 0.9),
    ],
    ids=["override", "over-configured", "request_params-wins", "extra_body-wins"],
)
async def test_a_temperature_override_is_sent_as_the_models_temperature(
    tmp_path: Path,
    authored: dict[str, Any],
    temperature: float,
) -> None:
    """An override replaces the model's temperature, so it sits where the SDK puts its ``temperature`` keyword.

    Agno set the override on the model, so authored ``request_params`` and ``extra_body`` still win over it.
    """
    built = _Built(
        tmp_path,
        {**_OPENAI_CHAT, "id": "gpt-4.1", "extra_kwargs": authored},
        _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
    )

    tool = ToolSpec(
        name="get_weather",
        description="Forecast.",
        parameters={"type": "object"},
        strict=None,
    )

    await _turn(built, ModelRequest(messages=[_user()], tools=[tool], overrides=RequestOverrides(temperature=0.2)))

    body = built.body()
    assert list(body) == ["model", "stream", "messages", "stream_options", "temperature", "tools"]
    assert body["temperature"] == temperature


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_config",
    [
        pytest.param(_OPENAI_CHAT, id="gpt-6"),
        pytest.param(
            {**_OPENAI_CHAT, "id": "gpt-4o", "extra_kwargs": {"extra_body": {"model": "gpt-6.2-sol"}}},
            id="fixed-model-override",
        ),
        pytest.param(
            {"provider": "openrouter", "id": "anthropic/claude-sonnet-5.6", "api_key": "test-key"},
            id="claude-5.6-through-openrouter",
        ),
        pytest.param(
            {"provider": "openrouter", "id": "anthropic/claude-fable-5.2@preset/review", "api_key": "test-key"},
            id="claude-fable-through-openrouter-preset",
        ),
        pytest.param(
            {
                "provider": "openrouter",
                "id": "openai/gpt-6.2-sol",
                "api_key": "test-key",
                "extra_kwargs": {"extra_body": {"model": "openai/gpt-4o@PRESET/review"}},
            },
            id="openrouter-uppercase-preset-falls-back-to-configured-sampling",
        ),
        pytest.param(
            {
                "provider": "openrouter",
                "id": "openai/gpt-6.2-sol",
                "api_key": "test-key",
                "extra_kwargs": {"models": ["openai/gpt-6.2-sol"], "extra_body": {"model": "openai/gpt-4o"}},
            },
            id="openrouter-models-fall-back-to-configured-sampling",
        ),
    ],
)
async def test_temperature_override_is_left_to_default_sampling_models(
    tmp_path: Path,
    model_config: dict[str, Any],
) -> None:
    built = _Built(tmp_path, model_config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[_user()], overrides=RequestOverrides(temperature=0.2)))

    assert built.adapter.capabilities.provider_default_sampling
    assert "temperature" not in built.body()


_DECISION_TOOL = ToolSpec(
    name="get_weather",
    description="Forecast.",
    parameters={"type": "object"},
    strict=None,
)
_DECISION_ROUTES = {
    "openai-chat": (_OPENAI_CHAT, "text"),
    "openai-responses": (_OPENAI_RESPONSES, "responses"),
    "cerebras": ({"provider": "cerebras", "id": "gpt-oss-120b", "api_key": "k"}, "text"),
    "groq": ({"provider": "groq", "id": "openai/gpt-oss-120b", "api_key": "k"}, "text"),
    "openrouter": ({"provider": "openrouter", "id": "z-ai/glm-5.3", "api_key": "k"}, "text"),
}


def _decision_reply(kind: str) -> dict[str, Any]:
    if kind == "responses":
        return _responses_reply(*_text_events("{}"), _completed())
    return _chat_reply(_chunk({"content": "{}"}, finish_reason="stop"))


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("in_extra_body", [False, True], ids=["request-params", "extra-body"])
async def test_plain_text_strips_authored_structured_output_from_the_wire(
    tmp_path: Path,
    api: str,
    *,
    in_extra_body: bool,
) -> None:
    """Explicit plain-text requests override both ways of configuring a wire format, but not verbosity."""
    fmt = {"type": "json_object"}
    if api == "chat":
        config = _OPENAI_CHAT
        fields = {"response_format": fmt}
    else:
        config = _OPENAI_RESPONSES
        fields = {"text": {"format": fmt, "verbosity": "low"}}
    params = {"extra_body": fields} if in_extra_body else fields
    built = _Built(tmp_path, {**config, "extra_kwargs": {"request_params": params}}, _decision_reply(api))
    request = ModelRequest(messages=[_user()])
    await _turn(built, replace(request, overrides=RequestOverrides(plain_text=True)))
    await _turn(built, request)
    plain, regular = built.body(0), built.body(1)
    if api == "chat":
        assert "response_format" not in plain
        assert regular["response_format"] == fmt
    else:
        assert plain["text"] == {"verbosity": "low"}
        assert regular["text"] == fields["text"]


async def _regular_and_decision_bodies(
    tmp_path: Path,
    model_config: dict[str, Any],
    request: ModelRequest,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Send ``request`` once as a reply and once as a decision (``tool_choice`` "none"), returning both wire bodies."""
    reply_kind = "responses" if model_config.get("api") == "responses" else "text"
    built = _Built(tmp_path, model_config, _decision_reply(reply_kind))
    await _turn(built, request)
    await _turn(built, replace(request, tool_choice="none"))
    return built.body(0), built.body(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", sorted(_DECISION_ROUTES))
@pytest.mark.parametrize("source", ["unset", "request_params", "extra_body"])
async def test_decisions_disable_tool_selection_after_authored_overrides(
    tmp_path: Path,
    route: str,
    source: str,
) -> None:
    """A decision never selects a function, whatever the config authored, and keeps the reply's tool prefix."""
    model_config = deepcopy(_DECISION_ROUTES[route][0])
    if source == "request_params":
        model_config["extra_kwargs"] = {"request_params": {"tool_choice": "required"}}
    elif source == "extra_body":
        model_config["extra_kwargs"] = {"request_params": {"extra_body": {"tool_choice": "required"}}}
    authored = deepcopy(model_config)

    regular, decision = await _regular_and_decision_bodies(
        tmp_path,
        model_config,
        ModelRequest(messages=[_user()], tools=[_DECISION_TOOL]),
    )

    assert decision["tool_choice"] == "none"
    assert regular.get("tool_choice") == (None if source == "unset" else "required")
    assert decision["tools"] == regular["tools"]
    assert model_config == authored


@pytest.mark.asyncio
@pytest.mark.parametrize("route", sorted(_DECISION_ROUTES))
@pytest.mark.parametrize("nested", [False, True], ids=["request-params", "extra-body"])
async def test_tool_free_reply_discards_authored_choice(tmp_path: Path, route: str, *, nested: bool) -> None:
    model_config = deepcopy(_DECISION_ROUTES[route][0])
    params = {"tool_choice": "required"}
    model_config["extra_kwargs"] = {"request_params": {"extra_body": params} if nested else params}
    kind = "responses" if model_config.get("api") == "responses" else "text"
    built = _Built(tmp_path, model_config, _decision_reply(kind))

    await _turn(built, ModelRequest(messages=[_user()], tools=[_DECISION_TOOL]).without_tools())

    assert not built.body().get("tools")
    assert "tool_choice" not in built.body()
    assert params == {"tool_choice": "required"}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_type", ["web_search", "code_interpreter", "mcp", "file_search"])
async def test_responses_decisions_disable_authored_hosted_tools(tmp_path: Path, tool_type: str) -> None:
    """Authored hosted tools stay in the request but cannot run, because the decision selects no tool."""
    model_config = {**_OPENAI_RESPONSES, "extra_kwargs": {"request_params": {"tools": [{"type": tool_type}]}}}

    regular, decision = await _regular_and_decision_bodies(tmp_path, model_config, ModelRequest(messages=[_user()]))

    assert decision["tool_choice"] == "none"
    assert decision["tools"] == regular["tools"] == [{"type": tool_type}]

    draft_root = tmp_path / "draft"
    draft_root.mkdir()
    built = _Built(draft_root, model_config, _decision_reply("responses"))
    draft = ModelRequest(
        messages=[_user()],
        tools=[_DECISION_TOOL],
        deferred_tools=DeferredTools(names=frozenset({_DECISION_TOOL.name})),
    ).without_tools()
    await _turn(built, draft)
    assert built.body(0)["tools"] == [{"type": tool_type}]
    assert built.body(0)["tool_choice"] == "none"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suffix", "params"),
    [
        (":online", {}),
        ("", {"plugins": [{"id": "web"}]}),
        ("", {"extra_body": {"web_search_options": {}}}),
    ],
    ids=["online-model", "web-plugin", "web-search-options"],
)
async def test_openrouter_responses_refuses_non_disableable_search(
    tmp_path: Path,
    suffix: str,
    params: dict[str, Any],
) -> None:
    """OpenRouter search options can run independently of the Responses tool selector."""
    config = {
        **_OPENROUTER_RESPONSES,
        "id": _OPENROUTER_RESPONSES["id"] + suffix,
        "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1", "request_params": params},
    }
    built = _Built(tmp_path, config, _decision_reply("responses"))

    with pytest.raises(ToolFreeRequestUnsupported, match="OpenRouter search"):
        await _turn(built, ModelRequest(messages=[_user()], tool_choice="none"))
    assert built.requests == []


@pytest.mark.asyncio
async def test_openrouter_responses_disables_ordinary_hosted_tools(tmp_path: Path) -> None:
    """The hosted tools declared in the Responses tool list still respect its selector."""
    tools = [{"type": "web_search"}]
    config = {
        **_OPENROUTER_RESPONSES,
        "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1", "request_params": {"tools": tools}},
    }
    built = _Built(tmp_path, config, _decision_reply("responses"))

    await _turn(built, ModelRequest(messages=[_user()], tool_choice="none"))

    assert built.body()["tool_choice"] == "none"
    assert built.body()["tools"] == tools


@pytest.mark.asyncio
async def test_responses_decisions_keep_the_deferred_tool_search_prefix(tmp_path: Path) -> None:
    request = ModelRequest(
        messages=[_user()],
        tools=[_DECISION_TOOL],
        deferred_tools=DeferredTools(names=frozenset({"get_weather"})),
    )

    regular, decision = await _regular_and_decision_bodies(tmp_path, _OPENAI_RESPONSES, request)

    assert decision["tool_choice"] == "none"
    assert decision["tools"] == regular["tools"]
    assert decision["tools"][0] == {"type": "tool_search"}
    assert decision["tools"][1]["defer_loading"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "error"),
    [
        ({**_OPENAI_CHAT, "id": "gpt-6-search-preview"}, "native Chat Completions search"),
        ({**_OPENAI_CHAT, "id": "gpt-5-search-api"}, "native Chat Completions search"),
        (
            {**_OPENAI_CHAT, "extra_kwargs": {"request_params": {"web_search_options": {}}}},
            "native Chat Completions search",
        ),
        (
            {**_OPENAI_CHAT, "extra_kwargs": {"request_params": {"extra_body": {"web_search_options": {}}}}},
            "native Chat Completions search",
        ),
        ({**_DECISION_ROUTES["openrouter"][0], "id": "openai/gpt-6-astra:online"}, "OpenRouter search"),
        (
            {**_DECISION_ROUTES["openrouter"][0], "extra_kwargs": {"models": ["openai/gpt-6-astra:online"]}},
            "OpenRouter search",
        ),
        (
            {**_DECISION_ROUTES["openrouter"][0], "extra_kwargs": {"request_params": {"plugins": [{"id": "web"}]}}},
            "OpenRouter search",
        ),
        ({**_DECISION_ROUTES["groq"][0], "id": "groq/compound"}, "Groq Compound"),
        ({**_DECISION_ROUTES["groq"][0], "id": "compound-beta-mini"}, "Groq Compound"),
        (
            {
                **_DECISION_ROUTES["groq"][0],
                "extra_kwargs": {"request_params": {"compound_custom": {"tools": {"enabled_tools": ["web_search"]}}}},
            },
            "Groq Compound",
        ),
        (
            {
                **_DECISION_ROUTES["groq"][0],
                "extra_kwargs": {"request_params": {"extra_body": {"model": "groq/compound"}}},
            },
            "Groq Compound",
        ),
    ],
    ids=[
        "chat-search-preview",
        "chat-search-api",
        "chat-web-search-options",
        "chat-extra-body-web-search-options",
        "openrouter-online-model",
        "openrouter-online-fallback-model",
        "openrouter-web-plugin",
        "groq-compound",
        "groq-compound-beta-mini",
        "groq-compound-custom",
        "groq-extra-body-compound-model",
    ],
)
async def test_decisions_fail_before_sending_on_routes_whose_hosted_search_always_runs(
    tmp_path: Path,
    model_config: dict[str, Any],
    error: str,
) -> None:
    built = _Built(tmp_path, model_config, _chat_reply())

    with pytest.raises(ToolFreeRequestUnsupported, match=error):
        await _turn(built, ModelRequest(messages=[_user()], tools=[_DECISION_TOOL], tool_choice="none"))

    assert built.requests == []


@pytest.mark.asyncio
async def test_tool_free_chat_rejects_presets_on_an_openai_compatible_openrouter_endpoint(tmp_path: Path) -> None:
    """The Chat adapter guard recognizes the endpoint even when configured as provider openai."""
    config = {
        **_OPENAI_CHAT,
        "id": "openai/gpt-5@preset/writer",
        "extra_kwargs": {"base_url": "https://openrouter.ai/api/v1/"},
    }
    built = _Built(tmp_path, config, _chat_reply())
    with pytest.raises(ToolFreeRequestUnsupported, match="native OpenRouter presets"):
        await _turn(built, ModelRequest(messages=[_user()], tool_choice="none"))
    assert not built.requests


@pytest.mark.asyncio
async def test_a_disabled_openrouter_web_plugin_still_lets_decisions_run_without_tools(tmp_path: Path) -> None:
    plugins = [{"id": "web", "enabled": False}, {"id": "response-healing"}]
    model_config = {**_DECISION_ROUTES["openrouter"][0], "extra_kwargs": {"request_params": {"plugins": plugins}}}

    regular, decision = await _regular_and_decision_bodies(
        tmp_path,
        model_config,
        ModelRequest(messages=[_user()], tools=[_DECISION_TOOL]),
    )

    assert decision == {**regular, "tool_choice": "none"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "use_thinking", "thinking"),
    [
        ("deepseek-flash", {"use_thinking": False}, {"type": "disabled"}),
        ("deepseek-v4-pro", {}, {"type": "enabled"}),
        ("deepseek-chat", {}, {"type": "enabled"}),
    ],
    ids=["turned-off", "default", "any-model-id"],
)
async def test_deepseek_thinking_follows_use_thinking(
    tmp_path: Path,
    model_id: str,
    use_thinking: dict[str, bool],
    thinking: dict[str, str],
) -> None:
    """Every DeepSeek model thinks unless the config turns it off, and without thinking no reasoning effort is sent."""
    config = {
        "provider": "deepseek",
        "id": model_id,
        "api_key": "k",
        "extra_kwargs": {**use_thinking, "reasoning_effort": "max"},
    }
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[_user()]))

    body = built.body()
    assert body.get("thinking") == thinking
    assert ("reasoning_effort" in body) is (thinking["type"] == "enabled")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "parallel"),
    [("llama-4-scout-17b-16e-instruct", False), ("gpt-oss-120b", True)],
    ids=["serial-tool-model", "configured"],
)
async def test_cerebras_parallel_tool_calls_follow_the_model_then_the_config(
    tmp_path: Path,
    model_id: str,
    parallel: bool,
) -> None:
    """The model Cerebras serves only with serial calls never gets parallel ones, whatever the config says."""
    config = {"provider": "cerebras", "id": model_id, "api_key": "k", "extra_kwargs": {"parallel_tool_calls": True}}
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[_user()], tools=[_DECISION_TOOL]))

    assert built.body()["parallel_tool_calls"] is parallel


class _Entity(BaseModel):
    name: str
    kind: str


class _Extraction(BaseModel):
    entities: list[_Entity]
    summary: str


@pytest.mark.asyncio
async def test_cerebras_structured_output_closes_every_object(tmp_path: Path) -> None:
    """Cerebras accepts a JSON schema only when every object, the nested models under ``$defs`` included, is closed."""
    built = _Built(
        tmp_path,
        {"provider": "cerebras", "id": "gpt-oss-120b", "api_key": "k"},
        _chat_reply(_chunk({"content": "{}"}, finish_reason="stop")),
    )
    await _turn(built, ModelRequest(messages=[_user()], output_schema=_Extraction))

    response_format = built.body()["response_format"]
    sent = response_format["json_schema"]
    # The format keeps the order the helper always sent: ``type`` first, the properties in field order.
    assert (list(response_format), list(sent)) == (["type", "json_schema"], ["name", "schema", "strict"])
    assert list(sent["schema"]["$defs"]["_Entity"]["properties"]) == list(_Entity.model_fields) == ["name", "kind"]
    assert sent["strict"] is True
    assert sent["schema"]["additionalProperties"] is False
    assert sent["schema"]["$defs"]["_Entity"]["additionalProperties"] is False
    assert sent["schema"]["properties"]["entities"]["items"] == {"$ref": "#/$defs/_Entity"}
    assert "additionalProperties" not in _Extraction.model_json_schema()


@pytest.mark.asyncio
async def test_responses_reasoning_summary_and_verbosity_reach_the_body(tmp_path: Path) -> None:
    extra_kwargs = {"reasoning_effort": "high", "reasoning_summary": "auto", "verbosity": "low"}
    built = _Built(
        tmp_path,
        {**_OPENAI_RESPONSES, "extra_kwargs": extra_kwargs},
        _responses_reply(*_text_events("ok"), _completed()),
    )

    await _turn(built, ModelRequest(messages=[_user()]))

    body = built.body()
    assert (body["reasoning"], body["text"]) == ({"effort": "high", "summary": "auto"}, {"verbosity": "low"})


_PACK = "Pack light."
_PACK_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": _PACK, "annotations": []}],
}
_PACK_REASONING = {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Think. "}]}
_PACK_SUMMARY_DELTA = {
    "type": "response.reasoning_summary_text.delta",
    "sequence_number": 1,
    "item_id": "rs_1",
    "output_index": 0,
    "summary_index": 0,
    "delta": "Think. ",
}


def _reasoning_reply(*, summary: bool) -> dict[str, Any]:
    output = [_PACK_REASONING, _PACK_MESSAGE] if summary else [_PACK_MESSAGE]
    created, text = _text_events(_PACK)
    return _responses_reply(created, *([_PACK_SUMMARY_DELTA] if summary else []), text, _completed(output))


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning", ["before-text", "hidden-between", "summary-between"])
async def test_responses_decode_measures_visible_text_not_the_reasoning_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reasoning: str,
) -> None:
    """Neither summaries nor hidden reasoning measure visible decode; reasoning between text deltas interrupts it."""
    patch_turn_clock(monkeypatch, 0, 1, 9, 9.25, 9.5, 10)
    created, text = _text_events("Pack ")
    usage = {**_RESPONSE_USAGE, "output_tokens": 1020, "output_tokens_details": {"reasoning_tokens": 1000}}
    ended = {**_completed(), "response": _response(output=[_PACK_REASONING, _PACK_MESSAGE], usage=usage)}
    reply = _responses_reply(
        created,
        *([_PACK_SUMMARY_DELTA] if reasoning == "before-text" else []),
        {**text, "sequence_number": 2, "output_index": 1},
        *([_item_event("added", _PACK_REASONING)] if reasoning == "hidden-between" else []),
        *([_PACK_SUMMARY_DELTA] if reasoning == "summary-between" else []),
        {**text, "sequence_number": 3, "output_index": 1, "delta": "light."},
        ended,
    )
    built = _Built(tmp_path, _OPENAI_RESPONSES, reply)

    turn = await complete(built.adapter, ModelRequest(messages=[_user()]))

    assert turn.message.reasoning_content == (None if reasoning == "hidden-between" else "Think. ")
    metrics = turn.usage
    assert metrics.duration is not None
    assert metrics.time_to_first_token == pytest.approx(metrics.duration - 9.0)
    assert (metrics.decode_output_tokens, metrics.decode_duration) == (
        (20, 0.25) if reasoning == "before-text" else (0, None)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra_kwargs", "summary", "stored"),
    [
        ({}, False, None),
        ({"reasoning": {"effort": "low"}}, False, None),
        ({"reasoning": {"effort": "low", "summary": "auto"}}, True, "Think. "),
        ({"reasoning": {"effort": "low"}, "reasoning_summary": "auto"}, True, "Think. "),
    ],
    ids=["unset", "authored", "authored-summary-in-reasoning", "reasoning-summary"],
)
async def test_a_response_stores_only_the_reasoning_summary_it_returns_as_reasoning(
    tmp_path: Path,
    *,
    extra_kwargs: dict[str, Any],
    summary: bool,
    stored: str | None,
) -> None:
    """Authored ``reasoning`` settings never make the output text a reply's reasoning, streamed or stored."""
    built = _Built(tmp_path, {**_OPENAI_RESPONSES, "extra_kwargs": extra_kwargs}, _reasoning_reply(summary=summary))

    events = [event async for event in built.adapter.stream(ModelRequest(messages=[_user()]))]

    deltas = [event for event in events if isinstance(event, (ReasoningDelta, TextDelta))]
    assert deltas == [*([ReasoningDelta("Think. ")] if summary else []), TextDelta(_PACK)]
    [turn] = [event for event in events if isinstance(event, TurnCompleted)]
    assert (turn.message.content, turn.message.reasoning_content) == (_PACK, stored)


def test_a_reasoning_summary_carries_when_the_model_began_reasoning() -> None:
    """A summary streams seconds after the model began reasoning, so its deltas carry when the reasoning item began."""
    stream = ResponsesStream(
        provider="openai",
        store=None,
        portable_replay=True,
        native_compaction=None,
        conversation_digest="",
    )
    reasoning_item = {"id": "rs_1", "type": "reasoning", "summary": []}
    stream.add(
        {"type": "response.output_item.added", "sequence_number": 0, "output_index": 0, "item": reasoning_item},
    )
    summary_arrives = time.monotonic()

    [delta] = stream.add(_PACK_SUMMARY_DELTA)

    assert isinstance(delta, ReasoningDelta)
    assert delta.text == "Think. "
    assert delta.started_at is not None
    assert delta.started_at < summary_arrives


def test_each_reasoning_summary_part_starts_a_paragraph() -> None:
    """Summary parts each open with a bold title; without a break, two titles run together as one garbled line."""
    stream = ResponsesStream(
        provider="codex",
        store=False,
        portable_replay=True,
        native_compaction=None,
        conversation_digest="",
    )
    parts = [("rs_1", 0, "**Comparing options**"), ("rs_1", 1, "**Refining the plan**"), ("rs_1", 1, " Trains win.")]

    deltas = [
        delta.text
        for index, (item_id, summary_index, text) in enumerate(parts)
        for delta in stream.add(
            {
                **_PACK_SUMMARY_DELTA,
                "sequence_number": index,
                "item_id": item_id,
                "summary_index": summary_index,
                "delta": text,
            },
        )
    ]

    assert deltas == ["**Comparing options**", "\n\n**Refining the plan**", " Trains win."]


@pytest.mark.asyncio
async def test_responses_tool_parameters_keep_a_list_of_types(tmp_path: Path) -> None:
    """An MCP tool may declare a nullable parameter as a list of types; Responses receives the list as authored."""
    tool = ToolSpec(
        name="search_issues",
        description="Search issues.",
        parameters={
            "type": "object",
            "properties": {"label": {"type": ["string", "null"]}, "limit": {"type": "integer"}},
        },
        strict=None,
    )
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed()))

    await _turn(built, ModelRequest(messages=[_user()], tools=[tool]))

    sent = built.body()["tools"][0]["parameters"]["properties"]
    assert sent == {"label": {"type": ["string", "null"]}, "limit": {"type": "integer"}}
    assert tool.parameters["properties"]["label"]["type"] == ["string", "null"]


@pytest.mark.asyncio
async def test_responses_wire_sets_strict_false_only_when_unset_strict_has_optional_properties(
    tmp_path: Path,
) -> None:
    """Responses emits ``strict: false`` when ``strict`` is unset on tools with optional properties (e.g. minimal bash).

    Explicit ``strict=True`` and ``strict=False`` are preserved verbatim, and ``strict=None`` stays omitted when every
    declared property is required or ``properties`` is empty/absent.
    """
    from mindroom.agent_cli.bash import minimal_bash_toolkit  # noqa: PLC0415

    (bash_fn,) = minimal_bash_toolkit().functions
    assert bash_fn.strict is None
    assert bash_fn.parameters["properties"]["kill_after"]["type"] == "integer"

    tools = [
        bash_fn.definition(),
        ToolSpec(
            name="explicit_strict_true",
            description="Strict.",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": []},
            strict=True,
        ),
        ToolSpec(
            name="explicit_strict_false",
            description="Non-strict.",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            strict=False,
        ),
        ToolSpec(
            name="all_required",
            description="All required.",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]},
            strict=None,
        ),
        ToolSpec(
            name="empty_properties",
            description="Empty.",
            parameters={"type": "object", "properties": {}},
            strict=None,
        ),
        ToolSpec(
            name="no_properties",
            description="Absent.",
            parameters={"type": "object"},
            strict=None,
        ),
    ]
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed()))

    await _turn(built, ModelRequest(messages=[_user()], tools=tools))

    by_name = {entry["name"]: entry for entry in built.body()["tools"]}
    assert by_name["bash"]["strict"] is False
    assert by_name["explicit_strict_true"]["strict"] is True
    assert by_name["explicit_strict_false"]["strict"] is False
    assert "strict" not in by_name["all_required"]
    assert "strict" not in by_name["empty_properties"]
    assert "strict" not in by_name["no_properties"]


@pytest.mark.asyncio
async def test_configured_groq_host_keeps_the_sdk_path(tmp_path: Path) -> None:
    config = {
        "provider": "groq",
        "id": "openai/gpt-oss-120b",
        "api_key": "k",
        "extra_kwargs": {"base_url": "http://groq.test"},
    }
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[_user()]))

    assert str(built.requests[0].url) == "http://groq.test/openai/v1/chat/completions"


def _client_options(prefix: str) -> dict[str, Any]:
    return {"timeout": 30, "default_headers": {"X-Origin": prefix}, "organization": f"org-{prefix}"}


_CONFIGURED_CLIENT = {"base_url": "http://configured.test/v1", **_client_options("configured")}
_CLIENT_PARAMS = {"base_url": "http://client.test/v1", **_client_options("client_params")}
_AZURE_CLIENT = {
    "azure_endpoint": "https://configured.openai.azure.com",
    "api_version": "2024-10-21",
    "default_headers": {"X-Origin": "configured"},
    "organization": "org-configured",
}


@pytest.mark.asyncio
async def test_client_options_set_in_extra_kwargs_reach_the_client(tmp_path: Path) -> None:
    """The endpoint, headers, and organization a Chat model sets directly in ``extra_kwargs`` reach the SDK client."""
    built = _Built(
        tmp_path,
        {**_OPENAI_CHAT, "extra_kwargs": _CONFIGURED_CLIENT},
        _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
    )

    await _turn(built, ModelRequest(messages=[_user()]))

    request = built.requests[0]
    assert (str(request.url), request.headers["x-origin"], request.headers["openai-organization"]) == (
        "http://configured.test/v1/chat/completions",
        "configured",
        "org-configured",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "reply", "url", "endpoint"),
    [
        (
            {**_OPENAI_CHAT, "extra_kwargs": {**_CONFIGURED_CLIENT, "client_params": _CLIENT_PARAMS}},
            _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
            "http://client.test/v1/chat/completions",
            "http://client.test/v1",
        ),
        (
            {**_OPENAI_RESPONSES, "extra_kwargs": {**_CONFIGURED_CLIENT, "client_params": _CLIENT_PARAMS}},
            _responses_reply(*_text_events("ok"), _completed()),
            "http://client.test/v1/responses",
            "http://client.test/v1",
        ),
        (
            {
                "provider": "azure",
                "id": "gpt-6-astra",
                "api_key": "test-key",
                "extra_kwargs": {
                    **_AZURE_CLIENT,
                    "client_params": {
                        "azure_endpoint": "https://client.openai.azure.com",
                        "api_version": "2025-04-01-preview",
                        "default_headers": {"X-Origin": "client_params"},
                        "organization": "org-client_params",
                    },
                },
            },
            _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
            "https://client.openai.azure.com/openai/deployments/gpt-6-astra/chat/completions"
            "?api-version=2025-04-01-preview",
            "https://client.openai.azure.com",
        ),
    ],
    ids=["chat", "responses", "azure"],
)
async def test_client_params_override_the_configured_client_options(
    tmp_path: Path,
    model_config: dict[str, Any],
    reply: dict[str, Any],
    url: str,
    endpoint: str,
) -> None:
    """``client_params`` win over the same options set directly in ``extra_kwargs``, endpoint included."""
    built = _Built(tmp_path, model_config, reply)

    await _turn(built, ModelRequest(messages=[_user()]))

    request = built.requests[0]
    assert (str(request.url), request.headers["x-origin"], request.headers["openai-organization"]) == (
        url,
        "client_params",
        "org-client_params",
    )
    assert built.provider.identity.endpoint == endpoint


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "reply"),
    [
        (_OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop"))),
        (_OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed())),
    ],
    ids=["chat", "responses"],
)
async def test_openai_default_tenant_header_omission_wins_across_casing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_config: dict[str, Any],
    reply: dict[str, Any],
) -> None:
    """The last spelling wins before the SDK overlays headers onto its canonical tenant defaults."""
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "openai-organization: org-custom\nopenai-project: project-custom")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-env")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "project-env")
    options = {
        "organization": "org-option",
        "prompt_cache_options": {"ttl": "30m"},
        "client_params": {
            "project": "project-option",
            "default_headers": {
                "openai-organization": "org-shadowed",
                "OpenAI-Organization": openai.omit,
                "openai-project": "project-shadowed",
                "OpenAI-Project": openai.omit,
            },
        },
    }
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx.Response:
        requests.append(request)
        return encoded_response(reply)

    async with httpx2.AsyncClient(transport=httpx2_transport(respond)) as http_client:
        adapter = build_provider(
            ModelConfig(**{**model_config, "extra_kwargs": options}),
            replace(_runtime(tmp_path), http_client=http_client),
        )
        await complete(adapter, ModelRequest(messages=[_user()]))

    assert "openai-organization" not in requests[0].headers
    assert "openai-project" not in requests[0].headers
    assert json.loads(requests[0].content)["prompt_cache_options"] == {"ttl": "30m"}
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS")
    monkeypatch.delenv("OPENAI_ORG_ID")
    monkeypatch.delenv("OPENAI_PROJECT_ID")
    unscoped = build_provider(
        ModelConfig(**{**model_config, "extra_kwargs": {"prompt_cache_options": {"ttl": "30m"}}}),
        _runtime(tmp_path),
    )
    assert adapter.cache_route_key == unscoped.cache_route_key


@pytest.mark.asyncio
@pytest.mark.parametrize("layer", ["none", "env", "default", "client", "extra", "request", "empty"])
async def test_responses_cache_routing_follows_the_wire_organization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    layer: str,
) -> None:
    """Fingerprint the winning organization, without recording any other header."""
    monkeypatch.delenv("OPENAI_ORG_ID", raising=False)
    monkeypatch.delenv("OPENAI_PROJECT_ID", raising=False)
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    if layer != "none":
        monkeypatch.setenv("OPENAI_ORG_ID", "org-env")
        monkeypatch.setenv("OPENAI_PROJECT_ID", "project-env")

    def headers(source: str) -> dict[str, str]:
        return {
            "oPeNaI-OrGaNiZaTiOn": f"org-{source}",
            "oPeNaI-PrOjEcT": f"project-{source}",
            "X-Private": "not-for-metadata",
        }

    layers: dict[str, dict[str, Any]] = {
        "default": {"organization": "org-config", "default_headers": headers("default")},
        "client": {"client_params": {"organization": "org-client-option", "default_headers": headers("client")}},
        "extra": {"extra_headers": headers("extra")},
        "request": {"request_params": {"extra_headers": headers("request")}},
        # The SDK overrides replace their header maps; they do not merge with the named settings.
        "empty": {"request_params": {"extra_headers": None}, "client_params": {"default_headers": {}, "project": ""}},
    }
    options: dict[str, Any] = {}
    if layer in layers:
        for key, layer_options in layers.items():
            options.update(layer_options)
            if key == layer:
                break
    built = _Built(
        tmp_path,
        {**_OPENAI_RESPONSES, "extra_kwargs": options},
        _responses_reply(*_text_events("ok"), _completed()),
    )

    await _turn(built, ModelRequest(messages=[_user()]))

    expected = {"none": None, "empty": "org-config"}.get(layer, f"org-{layer}")
    assert built.requests[0].headers.get("openai-organization") == expected
    expected_project = {"none": None, "empty": ""}.get(layer, f"project-{layer}")
    assert built.requests[0].headers.get("openai-project") == expected_project
    params = built.provider.model_params
    assert params.get("organization") == options.get("organization")
    assert "not-for-metadata" not in json.dumps(params)
    wire_headers = {
        key: value
        for key in ("openai-organization", "openai-project", "x-private")
        if (value := built.requests[0].headers.get(key)) is not None
    }
    identity = built.adapter.identity
    assert built.adapter.cache_route_key == v2_digest(
        (
            identity.id,
            identity.provider,
            identity.endpoint,
            "openai",
            built.body()["model"],
            wire_headers,
            {},
            (None, None),
            None,
            None,
            None,
            None,
            None,
            None,
        ),
    )


_CACHE_WIRE_CASES = [
    pytest.param(_OPENAI_CHAT, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")), "messages", id="chat"),
    pytest.param(_OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed()), "input", id="responses"),
]


@pytest.mark.parametrize("config", [_OPENAI_CHAT, _OPENAI_RESPONSES], ids=["chat", "responses"])
@pytest.mark.parametrize("cache_key", [None, "cache-bucket"], ids=["legacy-user", "explicit-key"])
def test_openai_legacy_user_buckets_cache_only_without_a_key(
    tmp_path: Path,
    config: dict[str, Any],
    cache_key: str | None,
) -> None:
    keys = []
    for user in ("user-A", "user-B"):
        extra = {"user": user, "request_params": {"prompt_cache_key": cache_key} if cache_key else {}}
        adapter = build_provider(ModelConfig(**config, extra_kwargs=extra), _runtime(tmp_path))
        keys.append(adapter.cache_route_key)

    assert (keys[0] == keys[1]) is (cache_key is not None)


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "reply", "history"), _CACHE_WIRE_CASES)
async def test_openai_custom_project_pins_wire_and_cache_route(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any],
    reply: dict[str, Any],
    history: str,
) -> None:
    """Changing the masked env project does nothing; changing the custom project affects the key and wire."""
    keys = []
    for ambient, pinned in (("ambient-A", "proj-A"), ("ambient-B", "proj-A"), ("ambient-B", "proj-B")):
        monkeypatch.setenv("OPENAI_PROJECT_ID", ambient)
        monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", f"ignored line\n oPeNaI-PrOjEcT : {pinned} \n X-Marker : a:b ")
        built = _Built(tmp_path_factory.mktemp("project"), config, reply)
        assert isinstance(built.adapter, (ChatAdapter, ResponsesAdapter))
        await _adapter_turn(built, ModelRequest(messages=[_user()]))
        assert built.requests[0].headers.get_list("openai-project") == [pinned]
        assert built.requests[0].headers["x-marker"] == "a:b"
        assert history in built.body()
        keys.append(built.adapter.cache_route_key)

    assert keys[0] == keys[1] != keys[2]


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [False, True], ids=["static", "bound"])
async def test_stored_responses_replay_the_transcript_after_a_project_change(
    tmp_path_factory: pytest.TempPathFactory,
    *,
    bound: bool,
) -> None:
    """Only the project that stored a response may chain to it, even if the conversation is unchanged."""

    def build(project: str) -> _Built:
        config = {**_OPENAI_RESPONSES, "extra_kwargs": {"default_headers": {"OpenAI-Project": project}}}
        completed = _completed()
        completed["response"]["id"] = f"resp_{project}"
        reply = _responses_reply(*_text_events("Pack a coat."), completed)
        return _Built(tmp_path_factory.mktemp("project"), config, reply)

    first = ModelRequest(messages=[_user()])
    project_a = build("proj-A")
    answer = (await _adapter_turn(project_a, first)).message
    stamp_request_identity(answer, project_a.adapter, first)
    history = replace(first, messages=(*first.messages, answer, _user("Anything else?")))
    await _adapter_turn(project_a, history)
    assert project_a.body(1)["previous_response_id"] == "resp_proj-A"
    assert project_a.body(1)["input"] == [{"role": "user", "content": "Anything else?"}]

    configured_b = build("proj-B")
    dispatched_b = project_a if bound else configured_b
    index = len(dispatched_b.requests)
    loop_thread = threading.get_ident()
    calls = 0

    def headers() -> dict[str, str]:
        nonlocal calls
        assert threading.get_ident() == loop_thread
        calls += 1
        return {"openai-project": "proj-B"}

    with bind_request_headers(headers if bound else None):
        assert dispatched_b.adapter.request_tokens(history) > 0
        assess_request_prompt_cache(dispatched_b.adapter, history, now=time.time())
        assert calls == 0
        next_answer = (await _adapter_turn(dispatched_b, history)).message
        stamp_request_identity(next_answer, dispatched_b.adapter, history)
        assert next_answer.meta.cache_routing == configured_b.adapter.cache_route_key
        assert calls == int(bound)
        next_answer.metrics.tokens = replace(next_answer.metrics.tokens, reasoning_tokens=271)
        later = replace(history, messages=(*history.messages, next_answer, _user("Thanks!")))
        estimated = dispatched_b.adapter.request_tokens(later)
        assert calls == int(bound)
        await _adapter_turn(dispatched_b, later)

    assert estimated == dispatched_b.adapter.request_tokens(later) + (271 if bound else 0)
    assert calls == (2 if bound else 0)
    assert [sent.headers.get_list("openai-project") for sent in dispatched_b.requests[index:]] == [["proj-B"]] * 2
    body = dispatched_b.body(index)
    assert "previous_response_id" not in body
    assert [item["role"] for item in body["input"]] == ["user", "assistant", "user"]
    assert "Pack a coat." in json.dumps(body["input"])
    assert dispatched_b.body(index + 1)["previous_response_id"] == next_answer.provider_data["response_id"]
    assert dispatched_b.body(index + 1)["input"] == [{"role": "user", "content": "Thanks!"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "reply", "history"), _CACHE_WIRE_CASES)
async def test_prompt_cache_sdk_defaults_share_route_policy_and_replay(
    tmp_path_factory: pytest.TempPathFactory,
    config: dict[str, Any],
    reply: dict[str, Any],
    history: str,
) -> None:
    first = ModelRequest(messages=[_user()])
    retention = {"prompt_cache_retention": "24h"}
    defaults = {"mode": "implicit", "ttl": "30m"}
    baseline = {**config, "extra_kwargs": {**retention, "prompt_cache_options": defaults}}
    before = _Built(tmp_path_factory.mktemp("before"), baseline, reply)
    answer = (await _adapter_turn(before, first)).message
    stamp_request_identity(answer, before.adapter, first)
    follow_up = replace(first, messages=(*first.messages, answer, _user("Anything else?")))
    now = answer.created_at + 2 * 3600
    policy = PromptCachePolicy(warm_ttl_seconds=1800, cold_ttl_seconds=86700)
    for options in (
        {},
        {"comparison_response_id": "a"},
        {"comparison_response_id": "b"},
        {"mode": "implicit"},
        {"ttl": "30m"},
        defaults,
    ):
        after_config = {**config, "extra_kwargs": {**retention, "prompt_cache_options": options}}
        after = _Built(tmp_path_factory.mktemp("after"), after_config, reply)
        assert isinstance(after.adapter, (ChatAdapter, ResponsesAdapter))
        assert after.adapter.settings.effective_prompt_cache_options() == defaults
        assert after.adapter.cache_route_key == before.adapter.cache_route_key
        assert configured_prompt_cache_policy(ModelConfig(**after_config)) == policy
        state = assess_request_prompt_cache(after.adapter, follow_up, now=now)
        assert state.status is PromptCacheStatus.EXPIRING
        assert state.policy == policy
        await _adapter_turn(after, follow_up)
        assert after.body()["prompt_cache_options"] == options
        if history == "input":
            assert after.body()["previous_response_id"] == answer.provider_data["response_id"]

    removed_config = {**config, "extra_kwargs": retention}
    removed = _Built(tmp_path_factory.mktemp("removed"), removed_config, reply).adapter
    assert isinstance(removed, (ChatAdapter, ResponsesAdapter))
    assert removed.settings.effective_prompt_cache_options() is None
    assert removed.cache_route_key != before.adapter.cache_route_key
    elastic_24h = PromptCachePolicy(warm_ttl_seconds=240, cold_ttl_seconds=FIXED_24H_PROMPT_CACHE.cold_ttl_seconds)
    assert configured_prompt_cache_policy(ModelConfig(**removed_config)) == elastic_24h
    assert removed.capabilities.prompt_cache == elastic_24h
    state = assess_request_prompt_cache(removed, follow_up, now=now)
    assert (state.status, state.reason) == (PromptCacheStatus.COLD, "routing_mismatch")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "config",
    [
        _OPENAI_CHAT,
        _OPENAI_RESPONSES,
        {**_OPENAI_CHAT, "api": None, "provider": "azure", "extra_kwargs": _AZURE_CLIENT},
    ],
    ids=["chat", "responses", "azure"],
)
async def test_sdk_project_env_defaults_identify_fresh_wire_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, Any],
) -> None:
    """A fresh client under a different SDK tenant default contacts a different cache partition."""
    reply = (
        _responses_reply(*_text_events("ok"), _completed())
        if config["api"] == "responses"
        else _chat_reply(_chunk({"content": "ok"}, finish_reason="stop"))
    )
    keys = []
    for project in ("proj-A", "proj-B"):
        monkeypatch.setenv("OPENAI_PROJECT_ID", project)
        root = tmp_path / project
        root.mkdir()
        built = _Built(root, config, reply)
        keys.append(built.adapter.cache_route_key)
        await _adapter_turn(built, ModelRequest(messages=[_user()]))
        assert built.requests[0].headers["openai-project"] == project

    assert keys[0] != keys[1]


@pytest.mark.asyncio
async def test_explicit_responses_breakpoint_does_not_prove_a_warm_conversation(tmp_path: Path) -> None:
    built = _Built(
        tmp_path,
        {**_OPENAI_RESPONSES, "extra_kwargs": {"prompt_cache_options": {"mode": "explicit"}}},
        _responses_reply(*_text_events("ok"), _completed()),
    )
    first = ModelRequest(messages=[Message(role="system", content="Be brief."), _user()])
    answer = (await _adapter_turn(built, first)).message
    stamp_request_identity(answer, built.adapter, first)
    later = replace(first, messages=(*first.messages, answer, _user("Anything else?")))

    assert built.body()["prompt_cache_options"] == {"mode": "explicit"}
    assert assess_request_prompt_cache(built.adapter, later, now=time.time()).status is PromptCacheStatus.DISABLED


@pytest.mark.asyncio
@pytest.mark.parametrize("sdk_item", [False, True], ids=["raw", "sdk"])
async def test_responses_mcp_credentials_reach_the_wire_but_not_run_metadata_or_request_log(
    tmp_path: Path,
    sdk_item: bool,
) -> None:
    tool = {"type": "mcp", "server_label": "lookup", "server_url": "https://lookup.test:8443"}
    wire_tool = {**tool, "server_url": "https://u:p@lookup.test:8443/v1/path-secret/mcp?api_key=query-secret#fragment"}
    top = {**wire_tool, "headers": {"X-Company-Login": "top-header-value"}, "authorization": "top-auth-value"}
    extra = {**wire_tool, "headers": {"X-Company-Login": "body-header-value"}, "authorization": "body-auth-value"}
    item = {"type": "tool_search_output", "call_id": "call_lookup"}
    inputs = [{**item, "tools": [extra]}]
    options = {
        "request_params": {"tools": [top], "input": ({**item, "tools": [top]},)},
        "extra_body": {"tools": [extra], **({} if sdk_item else {"input": inputs})},
    }
    built = _Built(
        tmp_path,
        {**_OPENAI_RESPONSES, "extra_kwargs": options},
        _responses_reply(*_text_events("ok"), _completed()),
    )
    adapter = built.adapter
    if sdk_item:
        assert isinstance(adapter, ResponsesAdapter)
        item.update(id="tso_lookup", execution="server", status="completed")
        inputs = [{**item, "tools": [top]}]
        sdk_input = ResponseToolSearchOutputItem.model_validate(inputs[0])
        params = {"tools": [top], "input": (sdk_input,)}
        adapter = replace(adapter, settings=replace(adapter.settings, request_params=params))
    log_dir = tmp_path / "requests"
    await complete(pipeline_provider(adapter, log_dir=log_dir), ModelRequest(messages=[_user()]))

    assert built.body()["tools"] == [extra]
    assert built.body()["input"] == inputs
    params = adapter.model_params
    assert params["request_params"]["tools"] == params["extra_body"]["tools"] == [tool]
    assert params["request_params"]["input"] == [{**item, "tools": [tool]}]
    if not sdk_item:
        assert params["extra_body"]["input"] == params["request_params"]["input"]
    (log_file,) = log_dir.glob("*.jsonl")
    logged = log_file.read_text()
    record = json.loads(logged.splitlines()[0])
    assert record["body"]["tools"] == [tool]
    assert record["body"]["input"] == [{**item, "tools": [tool]}]
    assert record["model_params"] == params
    assert all(
        secret not in logged
        for secret in ("top-header-value", "top-auth-value", "body-header-value", "body-auth-value")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "reply", "history"), _CACHE_WIRE_CASES)
async def test_cache_identity_tracks_wire_overrides_not_decoding_or_credentials(
    tmp_path: Path,
    config: dict[str, Any],
    reply: dict[str, Any],
    history: str,
) -> None:
    """Different wire credentials, trace data, and decoding settings can reuse the same cache prefix."""

    def build(name: str, *, changed: bool = False) -> _Built:
        root = tmp_path / name
        root.mkdir()
        useful = {"reasoning_effort": "high"} if history == "messages" else {"instructions": "A different task."}
        options = {
            "default_headers": {"X-Api-Key": f"private-header-{name}", "X-Request-ID": name},
            "default_query": {"token": f"private-query-{name}", "shard": f"shadowed-{name}"},
            "request_params": {
                "extra_query": {"shard": "effective"},
                "extra_body": {
                    "top_p": 0.8 if name == "base" else 0.9,
                    "metadata": {"trace": name},
                    **(useful if changed else {}),
                },
            },
        }
        return _Built(root, {**config, "api_key": f"private-key-{name}", "extra_kwargs": options}, reply)

    base, rotated, rewritten = build("base"), build("rotated"), build("rewritten", changed=True)
    request = ModelRequest(messages=[_user()])
    for name, built in (("base", base), ("rotated", rotated), ("rewritten", rewritten)):
        await _adapter_turn(built, request)
        sent = built.requests[0]
        assert sent.headers["authorization"] == f"Bearer private-key-{name}"
        assert sent.headers["x-api-key"] == f"private-header-{name}"
        assert sent.url.params["token"] == f"private-query-{name}"
        assert sent.url.params["shard"] == "effective"
        assert "private-" not in json.dumps(built.adapter.model_params)

    assert base.body()["top_p"] != rotated.body()["top_p"]
    assert base.body()["metadata"] != rotated.body()["metadata"]
    assert base.adapter.cache_route_key == rotated.adapter.cache_route_key == rewritten.adapter.cache_route_key
    key = base.adapter.context_key(request)
    assert is_v2_stamp(key)
    assert key == rotated.adapter.context_key(request) != rewritten.adapter.context_key(request)
    field = "reasoning_effort" if history == "messages" else "instructions"
    assert field not in rotated.body()
    assert field in rewritten.body()


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "reply", "history"), _CACHE_WIRE_CASES)
@pytest.mark.parametrize("raw_layer", ["extra_body", "request_params"])
async def test_authored_wire_history_has_no_request_prefix_identity(
    tmp_path: Path,
    config: dict[str, Any],
    reply: dict[str, Any],
    history: str,
    raw_layer: str,
) -> None:
    """The effective raw history is dispatched, but the typed history can't prove its prefix."""
    raw = [{"role": "user", "content": text} for text in ("Authored history.", "Authored followup.")]
    built = _Built(tmp_path, {**config, "extra_kwargs": {raw_layer: {history: raw}}}, reply)
    request = ModelRequest(messages=[_user()])
    assert built.adapter.context_key(request) is None
    assert request_prefixes(built.adapter, request) == [None, None]
    sizer = RequestSizer(built.adapter, configured_provider="openai")
    size = sizer.size(request)
    assert not size.reported
    assert size.tokens == sizer.size(replace(request, messages=())).tokens > 0
    await _adapter_turn(built, request)
    assert built.body()[history] == raw


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_layer", ["extra_body", "request_params"])
async def test_responses_authored_continuation_has_no_identity_unless_portable(tmp_path: Path, raw_layer: str) -> None:
    """A server-side prefix named by the config is unknowable; explicit portable replay removes the override."""
    built = _Built(
        tmp_path,
        {**_OPENAI_RESPONSES, "extra_kwargs": {raw_layer: {"previous_response_id": "resp_external"}}},
        _responses_reply(*_text_events("ok"), _completed()),
    )
    request = ModelRequest(messages=[_user()])
    portable = replace(request, portable_replay=True)
    assert request_prefixes(built.adapter, request) == [None, None]
    assert is_v2_stamp(built.adapter.context_key(portable))
    await _adapter_turn(built, request)
    await _adapter_turn(built, portable)
    assert built.body()["previous_response_id"] == "resp_external"
    assert "previous_response_id" not in built.body(1)


@pytest.mark.asyncio
async def test_responses_authored_conversation_has_no_identity_even_when_portable(tmp_path: Path) -> None:
    built = _Built(
        tmp_path,
        {**_OPENAI_RESPONSES, "extra_kwargs": {"request_params": {"conversation": "conv_external"}}},
        _responses_reply(*_text_events("ok"), _completed()),
    )
    request = ModelRequest(messages=[_user()], portable_replay=True)
    assert request_prefixes(built.adapter, request) == [None, None]
    await _adapter_turn(built, request)
    assert built.body()["conversation"] == "conv_external"


@pytest.mark.asyncio
@pytest.mark.parametrize(("config", "reply", "history"), _CACHE_WIRE_CASES)
@pytest.mark.parametrize("name", ["OpenAI-Organization", "X-Tenant-ID", "x-portkey-config"])
async def test_dynamic_cache_route_rejects_warm_changes_and_ignores_run_headers(
    tmp_path: Path,
    config: dict[str, Any],
    reply: dict[str, Any],
    history: str,
    name: str,
) -> None:
    """A bound routing override preserves the next turn's prefix without proving a hit."""
    portkey = name == "x-portkey-config"
    defaults = {} if portkey else {name: "tenant-static"}
    bound_value = "backend-a" if portkey else "tenant-live"
    built = _Built(tmp_path, {**config, "extra_kwargs": {"default_headers": defaults}}, reply)
    request = ModelRequest(messages=[_user()])
    warm = replace(request, overrides=RequestOverrides(warm_cache_only=True))
    injected = {"x-run": "run-42"}
    calls = 0

    def headers() -> dict[str, str]:
        nonlocal calls
        calls += 1
        return injected

    with bind_request_headers(headers):
        static = built.adapter.cache_route_key
        assert is_v2_stamp(built.adapter.context_key(warm))
        assert calls == 0
        unchanged = await _adapter_turn(built, warm)
        assert unchanged.message.meta.cache_routing is None
        injected[name.lower()] = bound_value
        with pytest.raises(WarmCacheUnavailableError, match=r"^routing_key_mismatch$"):
            await _adapter_turn(built, warm)
        assert len(built.requests) == 1
        changed = await _adapter_turn(built, request)
        stamp = changed.message.meta.cache_routing
        assert is_v2_stamp(stamp)
        assert stamp != static

    later = replace(request, messages=(*request.messages, changed.message, _user("Anything else?")))
    now = time.time()
    assert assess_request_prompt_cache(built.adapter, later, now=now).reason == "routing_mismatch"
    with bind_request_headers(headers):
        cache = assess_request_prompt_cache(built.adapter, later, now=now)
        assert (cache.status, cache.reason) == (PromptCacheStatus.UNKNOWN, "prefix_unverified")
        assert not cache.allows_prefix_mutation
        assert not cache.is_cold
        assert cache.policy is not None
        expired = assess_request_prompt_cache(built.adapter, later, now=now + cache.policy.cold_ttl_seconds + 1)
        assert (expired.status, expired.reason) == (PromptCacheStatus.COLD, "idle_expired")
        assert calls == 3
        assert (await _adapter_turn(built, later)).message.meta.cache_routing == stamp

    assert calls == 4
    assert all(sent.headers["x-run"] == "run-42" for sent in built.requests)
    assert [sent.headers.get_list(name) for sent in built.requests] == [
        [] if portkey else ["tenant-static"],
        [bound_value],
        [bound_value],
    ]
    assert history in built.body(1)


@pytest.mark.asyncio
async def test_callback_only_portkey_virtual_key_refuses_warmth_and_foreign_replay(tmp_path: Path) -> None:
    built = _Built(tmp_path, _OPENAI_RESPONSES, _responses_reply(*_text_events("ok"), _completed()))
    first = ModelRequest(messages=[_user()])
    answer = (await _adapter_turn(built, first)).message
    stamp_request_identity(answer, built.adapter, first)
    history = replace(first, messages=(*first.messages, answer, _user("Anything else?")))
    await _adapter_turn(built, history)
    assert built.body(1)["previous_response_id"] == answer.provider_data["response_id"]

    key = "private-virtual-key"
    log_dir = tmp_path / "requests"
    with bind_request_headers(lambda: {"X-Portkey-Virtual-Key": key}), capture_logs() as logs:
        warm = replace(history, overrides=RequestOverrides(warm_cache_only=True))
        with pytest.raises(WarmCacheUnavailableError, match=r"^routing_key_mismatch$"):
            await _adapter_turn(built, warm)
        assert len(built.requests) == 2
        await complete(pipeline_provider(built.adapter, log_dir=log_dir), history)

    assert built.requests[2].headers["x-portkey-virtual-key"] == key
    assert "previous_response_id" not in built.body(2)
    assert [item["role"] for item in built.body(2)["input"]] == ["user", "assistant", "user"]
    (log_file,) = log_dir.glob("*.jsonl")
    assert key not in log_file.read_text()
    assert key not in repr(logs)


@pytest.mark.asyncio
async def test_a_client_params_key_needs_no_shared_key(tmp_path: Path) -> None:
    """The client sends ``client_params.api_key`` over every other key, so the shared one may be unset."""
    model_config = {
        "provider": "openai",
        "id": "gpt-4.1",
        "api": "chat_completions",
        "extra_kwargs": {"client_params": {"base_url": "http://proxy.test/v1", "api_key": "proxy-key"}},
    }
    built = _Built(tmp_path, model_config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[_user()]))

    assert built.requests[0].headers["authorization"] == "Bearer proxy-key"


@pytest.mark.asyncio
async def test_an_azure_model_sends_once_with_its_configured_timeout(tmp_path: Path) -> None:
    """``timeout`` set in ``extra_kwargs`` reaches the Azure client, which never retries, as on the other routes."""
    model_config = {
        "provider": "azure",
        "id": "gpt-6-astra",
        "api_key": "test-key",
        "extra_kwargs": {**_AZURE_CLIENT, "timeout": 30, "client_params": {"max_retries": 2}},
    }
    built = _Built(tmp_path, model_config, _json_reply({"error": {"message": "down"}}, status=500))

    with pytest.raises(ProviderError):
        await _adapter_turn(built, ModelRequest(messages=[_user()]))

    assert len(built.requests) == 1
    assert built.requests[0].extensions["timeout"]["read"] == 30


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_base_url", "host"),
    [("http://client.test", "http://client.test"), (None, "http://groq.test"), ("", "http://groq.test")],
)
async def test_client_params_base_url_is_the_groq_host_when_set(
    tmp_path: Path,
    client_base_url: str | None,
    host: str,
) -> None:
    config = {
        "provider": "groq",
        "id": "openai/gpt-oss-120b",
        "api_key": "k",
        "extra_kwargs": {"base_url": "http://groq.test", "client_params": {"base_url": client_base_url}},
    }
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))

    await _turn(built, ModelRequest(messages=[_user()]))

    assert str(built.requests[0].url) == f"{host}/openai/v1/chat/completions"
    assert built.provider.identity.endpoint == f"{host}/openai/v1"


@pytest.mark.asyncio
async def test_kimi_borrows_the_login_token_for_every_request(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    borrowed: list[str | None] = []

    def borrow(*, kimi_home: str | None) -> str:
        borrowed.append(kimi_home)
        return f"token-{len(borrowed)}"

    monkeypatch.setattr(openai_build, "borrow_kimi_token", borrow)
    built = _Built(
        tmp_path,
        {"provider": "kimi_code", "id": "kimi-code/k3"},
        _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")),
    )

    await _turn(built, ModelRequest(messages=[_user()]))
    await _turn(built, ModelRequest(messages=[_user()]))

    assert len(borrowed) == 2
    assert [request.headers["authorization"] for request in built.requests] == ["Bearer token-1", "Bearer token-2"]
    assert built.body()["model"] == "k3"


def test_unknown_extra_kwargs_are_rejected_with_the_valid_keys(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)

    with pytest.raises(ValueError, match="Unsupported extra_kwargs for provider 'openai': reasoning_efort") as info:
        build_provider(ModelConfig(**{**_OPENAI_RESPONSES, "extra_kwargs": {"reasoning_efort": "high"}}), runtime)

    assert "reasoning_effort" in str(info.value)
    with pytest.raises(ValueError, match="extra_body"):
        build_provider(ModelConfig(provider="groq", id="m", extra_kwargs={"extra_body": {}}), runtime)


# --- Routing and identity -------------------------------------------------------------------------------------


def _runtime(tmp_path: Path, **env: str) -> ProviderRuntime:
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "data", process_env=env)
    return provider_runtime(paths)


@pytest.mark.parametrize("model_id", ["anthropic/claude-opus-5.5", "anthropic/claude-opus-5.6"])
def test_openrouter_system_updates_ignore_replaced_routing_overrides(tmp_path: Path, model_id: str) -> None:
    runtime = _runtime(tmp_path)
    config = ModelConfig(
        provider="openrouter",
        id=model_id,
        api_key="test-key",
        extra_kwargs={"extra_body": {"provider": {"order": ["other"]}}},
    )
    assert build_provider(config, runtime).capabilities.system_updates is None

    replaced = config.model_copy(
        update={"extra_kwargs": {**(config.extra_kwargs or {}), "request_params": {"extra_body": None}}},
    )
    assert build_provider(replaced, runtime).capabilities.system_updates is not None


@pytest.mark.parametrize(
    ("config", "provider", "endpoint"),
    [
        ({"provider": "openai", "id": "gpt-4.1"}, "OpenAI", "https://api.openai.com/v1"),
        ({"provider": "openai", "id": "gpt-6-astra"}, "OpenAI", "https://api.openai.com/v1"),
        (
            {"provider": "codex", "id": "gpt-6.1-sol"},
            "OpenAI Codex",
            "https://chatgpt.com/backend-api/codex",
        ),
        (
            {"provider": "openai-codex", "id": "gpt-6.1-sol"},
            "OpenAI Codex",
            "https://chatgpt.com/backend-api/codex",
        ),
        ({"provider": "kimi_code", "id": "k3"}, "Kimi", "https://api.kimi.com/coding/v1"),
        (
            {
                "provider": "azure",
                "id": "gpt-6-astra",
                "extra_kwargs": {"azure_endpoint": "https://r.openai.azure.com/"},
            },
            "Azure",
            "https://r.openai.azure.com",
        ),
        ({"provider": "openrouter", "id": "z-ai/glm-5.3"}, "OpenRouter", "https://openrouter.ai/api/v1"),
        ({"provider": "deepseek", "id": "deepseek-flash"}, "DeepSeek", "https://api.deepseek.com"),
        ({"provider": "zai", "id": "glm-5.3"}, "ZAI", "https://api.z.ai/api/paas/v4"),
        ({"provider": "llama_cpp", "id": "qwen"}, "LlamaCpp", "http://127.0.0.1:8080/v1"),
        ({"provider": "groq", "id": "openai/gpt-oss-120b"}, "Groq", "https://api.groq.com/openai/v1"),
        ({"provider": "Cerebras", "id": "gpt-oss-120b"}, "Cerebras", "https://api.cerebras.ai/v1"),
    ],
)
def test_identity_strings_match_the_stored_provider_names(
    tmp_path: Path,
    config: dict[str, Any],
    provider: str,
    endpoint: str,
) -> None:
    identity = build_provider(ModelConfig(**config), _runtime(tmp_path)).identity

    assert (identity.provider, identity.endpoint) == (provider, endpoint)


def test_openai_routes_pick_responses_only_where_it_is_selected_or_searchable(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    proxied = _runtime(tmp_path, OPENAI_BASE_URL="http://localhost:4000/v1")
    gpt6 = ModelConfig(provider="openai", id="gpt-6-astra")

    assert isinstance(build_provider(gpt6, runtime), ResponsesAdapter)
    assert isinstance(build_provider(gpt6, proxied), ChatAdapter)
    client_proxied = ModelConfig(
        provider="openai",
        id="gpt-6-astra",
        extra_kwargs={"client_params": {"base_url": "http://localhost:4000/v1"}},
    )
    assert isinstance(build_provider(client_proxied, runtime), ChatAdapter)
    assert isinstance(
        build_provider(ModelConfig(provider="openai", id="gpt-6-astra", api="chat_completions"), runtime),
        ChatAdapter,
    )
    assert isinstance(
        build_provider(ModelConfig(provider="openai", id="gpt-4.1", api="responses"), runtime),
        ResponsesAdapter,
    )


@pytest.mark.asyncio
async def test_implicit_openai_chat_route_ignores_model_override(tmp_path: Path) -> None:
    config = {
        **_OPENAI_CHAT,
        "id": "gpt-4.1",
        "api": None,
        "extra_kwargs": {"max_completion_tokens": 2048, "request_params": {"model": "gpt-5.4"}},
    }
    check_extra_kwargs(ModelConfig(**config), _runtime(tmp_path).runtime_paths)
    built = _Built(tmp_path, config, _chat_reply(_chunk({"content": "ok"}, finish_reason="stop")))
    assert isinstance(built.adapter, ChatAdapter)
    assert built.adapter.capabilities.provider_default_sampling is True

    await _adapter_turn(built, ModelRequest(messages=[_user()]))
    assert built.body()["model"] == "gpt-5.4"
    assert built.body()["max_completion_tokens"] == 2048


@pytest.mark.parametrize("api", [None, "chat_completions"])
def test_openrouter_stays_on_chat_completions_without_responses_opt_in(tmp_path: Path, api: str | None) -> None:
    runtime = _runtime(tmp_path)
    model = ModelConfig.model_validate({"provider": "openrouter", "id": "openai/gpt-6.2-sol", "api": api})

    assert isinstance(build_provider(model, runtime), ChatAdapter)
    assert "models" in accepted_extra_kwargs(model, runtime.runtime_paths)


def test_openrouter_claude_cache_breakpoints_are_chat_only(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)
    chat = ModelConfig(provider="openrouter", id="anthropic/claude-sonnet-5.6", api_key="test-openrouter-key")
    responses = chat.model_copy(update={"api": "responses"})

    assert build_provider(chat, runtime).capabilities.prompt_cache == EXTENDED_PROMPT_CACHE
    assert build_provider(responses, runtime).capabilities.prompt_cache == ELASTIC_PROMPT_CACHE


def test_openrouter_responses_custom_proxy_keeps_generic_responses_capabilities(tmp_path: Path) -> None:
    model = ModelConfig(
        provider="openrouter",
        api="responses",
        id="openai/gpt-6.2-sol",
        extra_kwargs={"base_url": "https://proxy.example/v1"},
    )
    adapter = build_provider(model, _runtime(tmp_path))

    assert isinstance(adapter, ResponsesAdapter)
    assert adapter.identity.endpoint == "https://proxy.example/v1"
    assert adapter.wire.store is None
    assert not adapter.capabilities.native_compaction
    assert adapter.capabilities.sticky_replay_recovery is None
    assert adapter.capabilities.replay_reset_scope is None


@pytest.mark.parametrize("model_id", ["gpt-6-astra", "gpt-7"])
def test_responses_capabilities_follow_model_and_endpoint(tmp_path: Path, model_id: str) -> None:
    runtime = _runtime(tmp_path)
    recent = build_provider(ModelConfig(provider="openai", id=model_id), runtime)
    gpt5 = build_provider(ModelConfig(provider="openai", id="gpt-5", api="responses"), runtime).capabilities
    stored = build_provider(
        ModelConfig(provider="openai", id=model_id, extra_kwargs={"store": True}),
        runtime,
    ).capabilities
    proxied = build_provider(
        ModelConfig(
            provider="openai",
            id=model_id,
            api="responses",
            extra_kwargs={"client_params": {"base_url": "http://localhost:4000/v1"}},
        ),
        runtime,
    )

    assert isinstance(recent, ResponsesAdapter)
    assert isinstance(proxied, ResponsesAdapter)
    assert recent.capabilities.native_tool_search
    assert recent.capabilities.native_compaction
    assert recent.wire.explicit_breakpoint
    assert not proxied.wire.explicit_breakpoint
    assert recent.capabilities.provider_default_sampling
    assert proxied.capabilities.provider_default_sampling
    assert (gpt5.native_tool_search, gpt5.native_compaction) == (False, False)
    assert stored.native_compaction is False
    assert (proxied.capabilities.native_tool_search, proxied.capabilities.native_compaction) == (False, False)
    assert recent.capabilities.omitted_media == frozenset({"audio", "video"})


@pytest.mark.asyncio
async def test_implicit_openai_responses_route_ignores_model_override(tmp_path: Path) -> None:
    config = {
        **_OPENAI_RESPONSES,
        "id": "gpt-6.2-sol",
        "api": None,
        "extra_kwargs": {"max_output_tokens": 2048, "request_params": {"model": "gpt-4.1"}},
    }
    check_extra_kwargs(ModelConfig(**config), _runtime(tmp_path).runtime_paths)
    built = _Built(tmp_path, config, _responses_reply(*_text_events("ok"), _completed()))
    adapter = built.adapter
    assert isinstance(adapter, ResponsesAdapter)
    native = adapter.native_compaction_settings(threshold=60_000, history_generation="gen1", allow_authored=False)
    await _adapter_turn(
        built,
        ModelRequest(messages=[Message(role="system", content="Be brief."), _user()], native_compaction=native),
    )

    body = built.body()
    assert body["model"] == "gpt-4.1"
    assert body["max_output_tokens"] == 2048
    assert body["input"][0]["content"] == "Be brief."
    assert "context_management" not in body
    assert native is None
    assert not adapter.wire.explicit_breakpoint
    assert not adapter.capabilities.native_tool_search
    assert not adapter.capabilities.native_compaction
    assert not adapter.capabilities.native_compaction_on_demand


def test_responses_fine_tune_supports_tool_search_but_not_native_compaction(tmp_path: Path) -> None:
    model = ModelConfig(provider="openai", id="ft:gpt-5.4-2026-01-01:org::abc")
    adapter = build_provider(model, _runtime(tmp_path))

    assert isinstance(adapter, ResponsesAdapter)
    assert adapter.capabilities.native_tool_search
    assert not adapter.capabilities.native_compaction


def test_non_openai_family_provider_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not an OpenAI-family provider"):
        build_provider(ModelConfig(provider="anthropic", id="claude-sonnet-5-6"), _runtime(tmp_path))


def _calls(*call_ids: str) -> list[dict[str, Any]]:
    return [{**_CALL, "id": call_id} for call_id in call_ids]


def _context_meter() -> Message:
    return runtime_enrichment_message(CONTEXT_GAUGE_KEY, "[meter] ctx ~2k | step 4", event="notice")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("Rain.", f"Rain.\n\n{_context_meter().get_content_string()}"),
        ("", _context_meter().get_content_string()),
        (
            [{"type": "text", "text": "Rain."}],
            [{"type": "text", "text": "Rain."}, {"type": "text", "text": _context_meter().get_content_string()}],
        ),
    ],
    ids=["text", "empty", "parts"],
)
async def test_chat_merges_a_context_meter_into_the_last_tool_result(
    tmp_path: Path,
    content: str | list[dict[str, Any]],
    expected: str | list[dict[str, Any]],
) -> None:
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply())
    assistant = Message(role="assistant", tool_calls=_calls("call_1", "call_2"))
    earlier = Message(role="tool", tool_call_id="call_1", content="Wind.")
    result = Message(role="tool", tool_call_id="call_2", content=deepcopy(content))
    meter = _context_meter()

    await _adapter_turn(built, ModelRequest(messages=[_user(), assistant, earlier, result, meter]))

    assert built.body()["messages"][2:] == [
        {"role": "tool", "tool_call_id": "call_1", "content": "Wind."},
        {"role": "tool", "tool_call_id": "call_2", "content": expected},
    ]
    assert result.content == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "follow_up",
    [
        _user(_context_meter().get_content_string()),  # A real user can write the same text as a meter.
        Message(role="user", content="Queued input.", meta=MessageMeta(queued_message_notice=True)),
        continuation_notice_message("Keep going."),
        runtime_enrichment_message(COMPACTION_STATUS_KEY, "Compaction failed.", event="notice"),
        Message(role="user", content=MEDIA_FOLLOW_UP_TEXT, images=[Image(url="https://example.com/forecast.png")]),
        replace(_context_meter(), images=[Image(url="https://example.com/forecast.png")]),
    ],
    ids=["user", "queued", "continuation", "compaction-status", "media-follow-up", "meter-with-media"],
)
async def test_chat_preserves_user_messages_after_a_tool_and_a_meter_after_a_user(
    tmp_path: Path,
    follow_up: Message,
) -> None:
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply())
    assistant = Message(role="assistant", tool_calls=_calls(_CALL_ID))
    result = Message(role="tool", tool_call_id=_CALL_ID, content="Rain.")
    meter = _context_meter()

    await _adapter_turn(built, ModelRequest(messages=[_user(), assistant, result, follow_up, meter]))

    content = follow_up.content
    if follow_up.images:
        content = [
            {"type": "text", "text": content},
            {"type": "image_url", "image_url": {"url": "https://example.com/forecast.png"}},
        ]
    assert built.body()["messages"][2:] == [
        {"role": "tool", "tool_call_id": _CALL_ID, "content": "Rain."},
        {"role": "user", "content": content},
        {"role": "user", "content": meter.content},
    ]


@pytest.mark.asyncio
async def test_chat_keeps_the_metered_tool_prefix_on_later_steps(tmp_path: Path) -> None:
    built = _Built(
        tmp_path,
        {"provider": "openrouter", "id": "deepseek/deepseek-v4.1-flash-1017", "api_key": "k"},
        _chat_reply(),
    )
    assistant = Message(role="assistant", tool_calls=_calls(_CALL_ID))
    result = Message(role="tool", tool_call_id=_CALL_ID, content="Rain.")
    meter = _context_meter()
    prefix = [_user(), assistant, result, meter]
    answer = Message(
        role="assistant",
        tool_calls=_calls("call_2"),
        provider_data={"reasoning_details": [{"type": "reasoning.encrypted", "data": "ZW5j"}]},
        metrics=MessageMetrics(tokens=TokenCounts(reasoning_tokens=37)),
    )
    next_result = Message(role="tool", tool_call_id="call_2", content="Sun.")
    later = ModelRequest(messages=[*prefix, answer, next_result])

    await _adapter_turn(built, ModelRequest(messages=prefix))
    await _adapter_turn(built, later)

    first = built.body()["messages"]
    assert first[-1] == {"role": "tool", "tool_call_id": _CALL_ID, "content": f"Rain.\n\n{meter.content}"}
    assert json.dumps(built.body(1)["messages"][: len(first)]) == json.dumps(first)
    # The same rendered text and encrypted reasoning cost must be counted, including after a merged meter.
    merged = replace(result, content=first[-1]["content"])
    equivalent = replace(later, messages=[prefix[0], assistant, merged, answer, next_result])
    without_cost = replace(later, messages=[*prefix, replace(answer, metrics=MessageMetrics()), next_result])
    for start in (0, 1):
        tokens = built.adapter.request_tokens(later, start=start)
        assert tokens == built.adapter.request_tokens(equivalent, start=start)
        assert tokens - built.adapter.request_tokens(without_cost, start=start) == 37


def _openrouter_tool_context(built: _Built, request: ModelRequest, *, wrapped: bool, folded: bool = False) -> str:
    wrapping = ("openrouter_gemini_tool_results",) if wrapped else ()
    folding = ("fold_tool_context_gauge",) if folded else ()
    return wire_context_key(
        cache_route_key=built.adapter.cache_route_key,
        body={"model": built.body()["model"]},
        request=request,
        flags=(*wrapping, *folding, None),
    )


@pytest.mark.asyncio
async def test_chat_meter_folding_retires_old_anchors_but_preserves_new_ones(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _Built(tmp_path, _OPENAI_CHAT, _chat_reply())
    assert isinstance(built.adapter, ChatAdapter)
    adapter = built.adapter
    before_meter = ModelRequest(
        messages=[
            _user(),
            Message(role="assistant", tool_calls=[_CALL]),
            Message(role="tool", content="Rain.", tool_call_id=_CALL_ID),
        ],
    )
    request = replace(before_meter, messages=[*before_meter.messages, _context_meter()])
    await _adapter_turn(built, request)
    # Before folding, plain Chat requests stamped their key with only the cache-control flag.
    old_key = wire_context_key(
        cache_route_key=adapter.cache_route_key,
        body={"model": built.body()["model"]},
        request=request,
        flags=(None,),
    )
    answer = Message(
        role="assistant",
        content="Bring a coat.",
        metrics=MessageMetrics(tokens=TokenCounts(input_tokens=1_000, output_tokens=5)),
        meta=MessageMeta(model=ModelProvenance(adapter.identity.id, adapter.identity.provider)),
    )
    old_answer = replace(answer)
    with monkeypatch.context() as patch:
        patch.setattr(ChatAdapter, "context_key", lambda _adapter, _request: old_key)
        stamp_request_identity(old_answer, adapter, request)
    stamp_request_identity(answer, adapter, request)

    sizer = RequestSizer(adapter, None)
    old_extension = replace(request, messages=[*request.messages, old_answer, _user("And tomorrow?")])
    fresh_extension = replace(request, messages=[*request.messages, answer, _user("And tomorrow?")])
    assert sizer.size_from_anchor(old_extension) is None
    assert sizer.size(fresh_extension).anchor_index == len(request.messages)
    assert adapter.context_key(before_meter) == adapter.context_key(request)
    before = request_prefixes(adapter, before_meter)
    assert request_prefixes(adapter, request)[: len(before)] == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "extra_kwargs"),
    [
        ("@preset/forecast", {}),
        ("openrouter/auto", {}),
        ("openrouter/free", {}),
        ("openrouter/auto-code", {}),
        (
            "deepseek/deepseek-v4.1-flash-1017",
            {"models": ["deepseek/deepseek-v4.1-flash-1017", "google/gemini-4-neon"]},
        ),
        ("deepseek/deepseek-v4.1-flash-1017", {"extra_body": {"fallbacks": ["google/gemini-4-neon"]}}),
        ("deepseek/deepseek-v4.1-flash-1017", {"request_params": {"route": "fallback"}}),
        ("deepseek/deepseek-v4.1-flash-1017", {"extra_body": {"preset": "forecast"}}),
    ],
    ids=["preset-model", "auto", "free", "auto-code", "model-list", "fallbacks", "authored-route", "authored-preset"],
)
async def test_openrouter_unpinned_chat_keeps_a_meter_separate_from_json_tool_output(
    tmp_path: Path,
    model_id: str,
    extra_kwargs: dict[str, Any],
) -> None:
    built = _Built(
        tmp_path,
        {"provider": "openrouter", "id": model_id, "api_key": "k", "extra_kwargs": extra_kwargs},
        _chat_reply(),
    )
    json_result = '{"forecast":"rain"}'
    assistant = Message(role="assistant", tool_calls=[_CALL])
    result = Message(role="tool", tool_call_id=_CALL_ID, content=json_result)
    meter = _context_meter()

    await _adapter_turn(built, ModelRequest(messages=[_user(), assistant, result, meter]))

    assert built.body()["messages"][2:] == [
        {"role": "tool", "tool_call_id": _CALL_ID, "content": json_result},
        {"role": "user", "content": meter.content},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_id",
    [
        "google/gemini-4-neon",
        "google/gemini-3.8-flash:thinking",
        "~google/gemini-pro-latest",
        "Google/Gemini-4-Neon",
    ],
)
async def test_openrouter_gemini_wraps_tool_results_as_json_objects(tmp_path: Path, model_id: str) -> None:
    """OpenRouter's Gemini translator parses ``{...}`` out of plain-text tool content unless it is a JSON object."""
    built = _Built(tmp_path, {"provider": "openrouter", "id": model_id, "api_key": "k"}, _chat_reply())
    text = 'Header\nextra_kwargs: {}\nSee `{viaServers: ["child.example"]}` 🚀\nFooter'
    assistant = Message(role="assistant", content="", tool_calls=_calls("call_1", "call_2", "call_3"))
    ok_result = Message(role="tool", content=text, tool_call_id="call_1", tool_name="get_weather")
    err_result = Message(
        role="tool",
        content="Failed with {code: 500}",
        tool_call_id="call_2",
        tool_name="get_weather",
        tool_call_error=True,
    )
    empty_err = Message(role="tool", content="", tool_call_id="call_3", tool_name="get_weather", tool_call_error=True)
    meter = _context_meter()

    await _turn(built, ModelRequest(messages=[_user(), assistant, ok_result, err_result, empty_err, meter]))

    sent = built.body()["messages"]
    assert json.loads(sent[2]["content"]) == {"result": text}
    assert json.loads(sent[3]["content"]) == {"error": "Failed with {code: 500}"}
    assert json.loads(sent[4]["content"]) == {"error": "The tool call failed without an error message."}
    assert sent[5:] == [{"role": "user", "content": meter.content}]
    # Wrapping happens only on the wire; stored messages stay plain text for cross-provider replay.
    assert ok_result.content == text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "extra_kwargs", "expect_wrapped"),
    [
        ("openrouter/auto", {"request_params": {"model": "google/gemini-4-neon"}}, True),
        ("openrouter/auto", {"extra_body": {"model": "google/gemini-4-neon"}}, True),
        ("google/gemini-4-neon", {"extra_body": {"model": "z-ai/glm-5.3"}}, False),
        (
            "openrouter/auto",
            {"request_params": {"model": "z-ai/glm-5.3"}, "extra_body": {"model": "google/gemini-4-neon"}},
            True,
        ),
        (
            "google/gemini-4-neon",
            {"request_params": {"model": "google/gemini-4-neon"}, "extra_body": {"model": "z-ai/glm-5.3"}},
            False,
        ),
    ],
    ids=[
        "request_params-gemini",
        "extra_body-gemini",
        "gemini-overridden-to-glm",
        "extra_body-gemini-wins-over-request_params",
        "extra_body-glm-wins-over-request_params",
    ],
)
async def test_openrouter_gemini_tool_wrapping_follows_authored_model_override(
    tmp_path: Path,
    model_id: str,
    extra_kwargs: dict[str, Any],
    expect_wrapped: bool,
) -> None:
    built = _Built(
        tmp_path,
        {"provider": "openrouter", "id": model_id, "api_key": "k", "extra_kwargs": extra_kwargs},
        _chat_reply(),
    )
    text = "Header\n{}\nFooter"
    assistant = Message(role="assistant", content="", tool_calls=[_CALL])
    result = Message(role="tool", content=text, tool_call_id="call_1", tool_name="get_weather")
    request = ModelRequest(messages=[_user(), assistant, result])

    await _turn(built, request)

    sent_content = built.body()["messages"][2]["content"]
    if expect_wrapped:
        assert json.loads(sent_content) == {"result": text}
    else:
        assert sent_content == text
    assert built.adapter.context_key(request) == _openrouter_tool_context(
        built,
        request,
        wrapped=expect_wrapped,
        folded=not expect_wrapped,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_body_model", [None, ""], ids=["null", "empty"])
@pytest.mark.parametrize(
    ("model_id", "request_params"),
    [("openrouter/auto", {"model": "google/gemini-4-neon"}), ("google/gemini-4-neon", {})],
    ids=["request_params-gemini", "configured-gemini"],
)
async def test_openrouter_gemini_null_or_empty_extra_body_model_is_the_effective_model(
    tmp_path: Path,
    model_id: str,
    request_params: dict[str, Any],
    extra_body_model: str | None,
) -> None:
    """The SDK sends an authored ``extra_body`` ``model`` over every other, even a null or empty one.

    The wire, the context key, and the request log all read that one model, so none of them takes the request for
    a Gemini one because the configured ID or ``request_params`` names a Gemini model.
    """
    log_dir = tmp_path / "request-logs"
    extra_kwargs = {"request_params": request_params, "extra_body": {"model": extra_body_model}}
    built = _Built(
        tmp_path,
        {"provider": "openrouter", "id": model_id, "api_key": "k", "extra_kwargs": extra_kwargs},
        _chat_reply(),
    )
    assert isinstance(built.adapter, ChatAdapter)
    provider = pipeline_provider(built.adapter, log_dir=log_dir)
    quoted_text = 'password="synthetic-quoted-value" followed by public text'
    compact_json = '{"result":"ok"}'
    assistant = Message(role="assistant", content="", tool_calls=_calls("call_1", "call_2"))
    quoted_tool = Message(role="tool", content=quoted_text, tool_call_id="call_1", tool_name="get_weather")
    compact_tool = Message(role="tool", content=compact_json, tool_call_id="call_2", tool_name="get_weather")
    request = ModelRequest(messages=[_user(), assistant, quoted_tool, compact_tool])

    await complete(provider, request)

    body = built.body()
    assert body["model"] == extra_body_model
    assert [message["content"] for message in body["messages"][2:]] == [quoted_text, compact_json]
    assert built.adapter.context_key(request) == _openrouter_tool_context(built, request, wrapped=False)
    (log_file,) = log_dir.glob("llm-requests-*.jsonl")
    logged_text = log_file.read_text(encoding="utf-8")
    assert "synthetic-quoted-value" not in logged_text
    logged_messages = json.loads(logged_text.splitlines()[0])["body"]["messages"]
    # Redacted as plain text, and a result that only looks like a wrapped one is neither decoded nor re-encoded.
    assert logged_messages[2]["content"] == 'password="***redacted***" followed by public text'
    assert logged_messages[3]["content"] == compact_json


@pytest.mark.asyncio
async def test_openrouter_gemini_wraps_multimodal_and_multipart_tool_results(tmp_path: Path) -> None:
    """Attached media stays beside one JSON-wrapped text part, and several text parts wrap as a list of their texts."""
    built = _Built(tmp_path, {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}, _chat_reply())
    call_ids = [f"call_{number}" for number in range(1, 7)]
    assistant = Message(role="assistant", content="", tool_calls=_calls(*call_ids))
    image_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    attached_image = Image(content=b"\x89PNG\r\n\x1a\n", mime_type="image/png")
    with_attached_image = Message(
        role="tool",
        content="Caption {}",
        tool_call_id="call_1",
        tool_name="get_weather",
        images=[attached_image],
    )
    multi_text_only = Message(
        role="tool",
        content=[{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2 {a: 1}"}],
        tool_call_id="call_2",
        tool_name="get_weather",
    )
    mixed_parts = Message(
        role="tool",
        content=[{"type": "text", "text": "Before {}"}, image_part],
        tool_call_id="call_3",
        tool_name="get_weather",
    )
    image_only = Message(role="tool", content=[image_part], tool_call_id="call_4", tool_name="get_weather")
    multi_text_around_inline_image = Message(
        role="tool",
        content=[{"type": "text", "text": "Part 1"}, image_part, {"type": "text", "text": "Part 2 {b: 2}"}],
        tool_call_id="call_5",
        tool_name="get_weather",
    )
    multi_text_with_attached_image = Message(
        role="tool",
        content=[{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2 {c: 3}"}],
        tool_call_id="call_6",
        tool_name="get_weather",
        images=[attached_image],
    )

    await _turn(
        built,
        ModelRequest(
            messages=[
                _user(),
                assistant,
                with_attached_image,
                multi_text_only,
                mixed_parts,
                image_only,
                multi_text_around_inline_image,
                multi_text_with_attached_image,
            ],
        ),
    )

    sent = built.body()["messages"]
    assert sent[2]["content"][0]["type"] == "text"
    assert json.loads(sent[2]["content"][0]["text"]) == {"result": "Caption {}"}
    assert sent[2]["content"][1]["type"] == "image_url"
    assert json.loads(sent[3]["content"]) == {"result": ["Part 1", "Part 2 {a: 1}"]}
    assert sent[4]["content"][0]["type"] == "text"
    assert json.loads(sent[4]["content"][0]["text"]) == {"result": "Before {}"}
    assert sent[4]["content"][1] == image_part
    assert sent[5]["content"] == [image_part]
    assert [part["type"] for part in sent[6]["content"]] == ["text", "image_url"]
    assert json.loads(sent[6]["content"][0]["text"]) == {"result": ["Part 1", "Part 2 {b: 2}"]}
    assert sent[6]["content"][1] == image_part
    assert [part["type"] for part in sent[7]["content"]] == ["text", "image_url"]
    assert json.loads(sent[7]["content"][0]["text"]) == {"result": ["Part 1", "Part 2 {c: 3}"]}


@pytest.mark.asyncio
async def test_openrouter_gemini_preserves_authored_cache_control_on_tool_text_part(tmp_path: Path) -> None:
    """Wrapping a marked text part keeps its ``cache_control`` so the automatic Claude ladder stays disabled."""
    built = _Built(
        tmp_path,
        {
            "provider": "openrouter",
            "id": "anthropic/claude-opus-5.6",
            "api_key": "k",
            "extra_kwargs": {"request_params": {"model": "google/gemini-4-neon"}},
        },
        _chat_reply(),
    )
    marker = {"type": "ephemeral"}
    assistant = Message(role="assistant", content="", tool_calls=[_CALL])
    marked = Message(
        role="tool",
        content=[{"type": "text", "text": "Marked {}", "cache_control": marker}],
        tool_call_id="call_1",
        tool_name="get_weather",
    )

    await _turn(
        built,
        ModelRequest(messages=[Message(role="system", content="System prompt"), _user(), assistant, marked]),
    )

    sent = built.body()["messages"]
    # The authored marker survived wrapping, so automatic Claude system-prompt breakpoints did not run.
    assert sent[0] == {"role": "system", "content": "System prompt"}
    assert sent[3]["content"][0]["cache_control"] == marker
    assert json.loads(sent[3]["content"][0]["text"]) == {"result": "Marked {}"}


@pytest.mark.asyncio
async def test_openrouter_gemini_wrapping_never_mixes_the_fields_of_several_text_parts(tmp_path: Path) -> None:
    """Several text parts keep only a ``cache_control`` marker, and one text part keeps all its fields.

    Fields merged across parts could put one part's value beside another part's ``name``, where the request log no
    longer reads it as the secret its own ``name`` labels it.
    """
    log_dir = tmp_path / "request-logs"
    built = _Built(tmp_path, {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}, _chat_reply())
    provider = pipeline_provider(built.adapter, log_dir=log_dir)
    labeled = {"name": "password", "value": "synthetic-meta-canary"}
    first_marker, last_marker = {"type": "ephemeral"}, {"type": "ephemeral", "ttl": "1h"}
    image_part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    contents = [
        [{"type": "text", "text": "Part 1", **labeled}, {"type": "text", "text": "Part 2", "name": "display"}],
        [{"type": "text", "text": "Only part", **labeled}],
        [
            {"type": "text", "text": "Part 1", **labeled, "cache_control": first_marker},
            image_part,
            {"type": "text", "text": "Part 2", "name": "display", "cache_control": last_marker},
        ],
    ]
    call_ids = [f"call_{number}" for number in range(1, len(contents) + 1)]
    assistant = Message(role="assistant", content="", tool_calls=_calls(*call_ids))
    results = [
        Message(role="tool", content=content, tool_call_id=call_id, tool_name="get_weather")
        for call_id, content in zip(call_ids, contents, strict=True)
    ]

    await complete(provider, ModelRequest(messages=[_user(), assistant, *results]))

    several_texts = json.dumps({"result": ["Part 1", "Part 2"]})
    one_text = json.dumps({"result": "Only part"})
    sent = [message["content"] for message in built.body()["messages"][2:]]
    assert sent == [
        several_texts,
        [{"type": "text", "text": one_text, **labeled}],
        [{"type": "text", "text": several_texts, "cache_control": last_marker}, image_part],
    ]
    (log_file,) = log_dir.glob("llm-requests-*.jsonl")
    logged_text = log_file.read_text(encoding="utf-8")
    assert "synthetic-meta-canary" not in logged_text
    logged = [message["content"] for message in json.loads(logged_text.splitlines()[0])["body"]["messages"][2:]]
    assert logged == [
        several_texts,
        [{"type": "text", "text": one_text, "name": "password", "value": "***redacted***"}],
        [{"type": "text", "text": several_texts, "cache_control": last_marker}, image_part],
    ]


@pytest.mark.asyncio
async def test_openrouter_gemini_request_log_redacts_secrets_inside_wrapped_tool_results(tmp_path: Path) -> None:
    """Request logging redacts decoded wrapped tool text once, keeping valid JSON and non-secret text intact."""
    log_dir = tmp_path / "request-logs"
    built = _Built(tmp_path, {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}, _chat_reply())
    provider = pipeline_provider(built.adapter, log_dir=log_dir)
    json_payload = '{"password": "synthetic-json-value", "public": "ok"}'
    kv_payload = "password=synthetic-kv-value\nnext=ok"
    quoted_payload = 'password="synthetic-quoted-value" followed by public text'
    assistant = Message(role="assistant", content="", tool_calls=_calls("call_1", "call_2", "call_3"))
    json_tool = Message(role="tool", content=json_payload, tool_call_id="call_1", tool_name="get_weather")
    multipart_tool = Message(
        role="tool",
        content=kv_payload,
        tool_call_id="call_2",
        tool_name="get_weather",
        images=[Image(content=b"\x89PNG\r\n\x1a\n", mime_type="image/png")],
    )
    quoted_tool = Message(role="tool", content=quoted_payload, tool_call_id="call_3", tool_name="get_weather")

    await complete(provider, ModelRequest(messages=[_user(), assistant, json_tool, multipart_tool, quoted_tool]))

    wire_messages = built.body()["messages"]
    assert json.loads(wire_messages[2]["content"]) == {"result": json_payload}
    assert json.loads(wire_messages[3]["content"][0]["text"]) == {"result": kv_payload}
    assert json.loads(wire_messages[4]["content"]) == {"result": quoted_payload}

    log_files = list(log_dir.glob("llm-requests-*.jsonl"))
    assert len(log_files) == 1
    logged_text = log_files[0].read_text(encoding="utf-8")
    assert "synthetic-json-value" not in logged_text
    assert "synthetic-kv-value" not in logged_text
    assert "synthetic-quoted-value" not in logged_text
    request_record = json.loads(logged_text.splitlines()[0])
    logged_messages = request_record["body"]["messages"]
    assert json.loads(logged_messages[2]["content"]) == {
        "result": '{"password": "***redacted***", "public": "ok"}',
    }
    assert json.loads(logged_messages[3]["content"][0]["text"]) == {
        "result": "password=***redacted***\nnext=ok",
    }
    assert json.loads(logged_messages[4]["content"]) == {
        "result": 'password="***redacted***" followed by public text',
    }


@pytest.mark.asyncio
async def test_openrouter_gemini_request_log_redacts_each_text_part_of_a_multipart_tool_result(tmp_path: Path) -> None:
    """The wrapper keeps each text part apart, so the log redacts a part as it would unwrapped.

    Redacted as one joined text, the API-key message of the first part would take the key or the opening quote of
    the second part for the credential and leave the real value in the open.
    """
    log_dir = tmp_path / "request-logs"
    built = _Built(tmp_path, {"provider": "openrouter", "id": "google/gemini-4-neon", "api_key": "k"}, _chat_reply())
    provider = pipeline_provider(built.adapter, log_dir=log_dir)
    message = "Invalid API key provided:"
    secrets = ["password: synthetic-canary-1", 'password="synthetic-canary-2"', "API key: synthetic-canary-3"]
    redacted = ["password: ***redacted***", 'password="***redacted***"', "API key: ***redacted***"]
    call_ids = [f"call_{number}" for number in range(1, len(secrets) + 1)]
    assistant = Message(role="assistant", content="", tool_calls=_calls(*call_ids))
    results = [
        Message(
            role="tool",
            content=[{"type": "text", "text": message}, {"type": "text", "text": secret}],
            tool_call_id=call_id,
            tool_name="get_weather",
        )
        for call_id, secret in zip(call_ids, secrets, strict=True)
    ]

    await complete(provider, ModelRequest(messages=[_user(), assistant, *results]))

    sent = [json.loads(sent_message["content"]) for sent_message in built.body()["messages"][2:]]
    assert sent == [{"result": [message, secret]} for secret in secrets]
    (log_file,) = log_dir.glob("llm-requests-*.jsonl")
    logged_text = log_file.read_text(encoding="utf-8")
    assert "synthetic-canary" not in logged_text
    logged_messages = json.loads(logged_text.splitlines()[0])["body"]["messages"][2:]
    logged = [json.loads(logged_message["content"]) for logged_message in logged_messages]
    # Each part reads as it does redacted alone, the message included.
    assert logged == [{"result": [redact_sensitive_data(message), hidden]} for hidden in redacted]


@pytest.mark.asyncio
async def test_request_log_does_not_parse_or_rewrite_non_gemini_tool_results(tmp_path: Path) -> None:
    """Unrelated routes skip wrapped-tool decoding so formatting stays byte-exact and deep JSON never recurses."""
    log_dir = tmp_path / "request-logs"
    built = _Built(tmp_path, {"provider": "openrouter", "id": "z-ai/glm-5.3", "api_key": "k"}, _chat_reply())
    provider = pipeline_provider(built.adapter, log_dir=log_dir)
    compact_json = '{"result":"ok"}'
    deeply_nested = '{"a":' * 1500 + "1" + "}" * 1500
    assistant = Message(role="assistant", content="", tool_calls=_calls("call_1", "call_2"))
    compact_tool = Message(role="tool", content=compact_json, tool_call_id="call_1", tool_name="get_weather")
    deep_tool = Message(role="tool", content=deeply_nested, tool_call_id="call_2", tool_name="get_weather")

    await complete(provider, ModelRequest(messages=[_user(), assistant, compact_tool, deep_tool]))

    log_files = list(log_dir.glob("llm-requests-*.jsonl"))
    assert len(log_files) == 1
    request_record = json.loads(log_files[0].read_text(encoding="utf-8").splitlines()[0])
    logged_messages = request_record["body"]["messages"]
    assert logged_messages[2]["content"] == compact_json
    assert logged_messages[3]["content"] == deeply_nested


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_config",
    [
        {"provider": "openrouter", "id": "anthropic/claude-opus-5.6", "api_key": "k"},
        {"provider": "openrouter", "id": "google/gemma-4-31b-it", "api_key": "k"},
        {"provider": "openrouter", "id": "z-ai/glm-5.3", "api_key": "k"},
        {"provider": "openai", "api": "chat_completions", "id": "google/gemini-4-neon", "api_key": "k"},
    ],
    ids=["openrouter-claude", "openrouter-gemma", "openrouter-glm", "openai-route"],
)
async def test_non_openrouter_gemini_routes_keep_plain_text_tool_results(
    tmp_path: Path,
    model_config: dict[str, Any],
) -> None:
    built = _Built(tmp_path, model_config, _chat_reply())
    text = "Header\nextra_kwargs: {}\nFooter"
    assistant = Message(role="assistant", content="", tool_calls=[_CALL])
    result = Message(role="tool", content=text, tool_call_id="call_1", tool_name="get_weather")

    await _turn(built, ModelRequest(messages=[_user(), assistant, result]))

    sent_content = built.body()["messages"][2]["content"]
    if model_config["id"].startswith("anthropic/"):
        assert sent_content[0]["text"] == text
    else:
        assert sent_content == text


def test_openrouter_gemini_upstream_issue_still_open() -> None:
    """Fail once OpenRouterTeam/docs#815 closes so we re-probe and revert the Gemini tool-result wrapper."""
    request = urllib.request.Request(
        "https://api.github.com/repos/OpenRouterTeam/docs/issues/815",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "mindroom-tests",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        pytest.skip(f"Could not check OpenRouterTeam/docs#815: HTTP {exc.code}")
    except (OSError, http.client.HTTPException, ValueError) as exc:
        pytest.skip(f"Could not check OpenRouterTeam/docs#815: {type(exc).__name__}")
    if not isinstance(payload, dict) or not isinstance(state := payload.get("state"), str):
        pytest.skip("Unexpected GitHub API payload for OpenRouterTeam/docs#815")
    assert state == "open", (
        "OpenRouterTeam/docs#815 is no longer open "
        f"(state={state!r}, state_reason={payload.get('state_reason')!r}). "
        "Re-probe OpenRouter Gemini tool-result wrapping and revert the workaround if fixed upstream."
    )
