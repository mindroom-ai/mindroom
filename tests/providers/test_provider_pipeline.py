"""The provider-neutral pipeline stages: retries, the idle limit, media fallback, tool search, and logging."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import subprocess
import sys
import threading
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.agent_loop.model_loop import EMPTY_REQUEST
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import AgentSpec, RunContext, UnstoredSession
from mindroom.config.models import DebugConfig
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.llm.errors import (
    _MODEL_SAFEGUARD_REFUSAL_MESSAGE,
    CONNECTION_ERROR,
    MALFORMED_TOOL_CALL,
    QUOTA_EXHAUSTED,
    SAFEGUARD_REFUSAL,
    STREAM_DEGENERATE,
    STREAM_STALLED,
    AuthenticationFailed,
    ContextWindowExceeded,
    InvalidRequest,
    ModelSafeguardRefusal,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from mindroom.llm.media import VIEWED_IMAGE_ID_PREFIX, Audio, File, Image, Video, image_format
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    Capabilities,
    DeferredTools,
    ModelIdentity,
    ModelRequest,
    ProviderCallSink,
    ReasoningDelta,
    ReportedUsage,
    RequestOverrides,
    StopReason,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    ToolSpec,
    TurnCompleted,
    UsageReported,
    complete,
    hosted_tool_started,
)
from mindroom.llm.request_context import bind_llm_request_log_context
from mindroom.llm.runs import RunRecord, RunStatus
from mindroom.llm.tool_search import portable_tool_search_stream
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers.errors import classify_provider_error
from mindroom.providers.pipeline import connectivity as connectivity_stage
from mindroom.providers.pipeline import request_log as request_log_stage
from mindroom.providers.pipeline import retry as retry_stage
from mindroom.providers.pipeline import webp as webp_stage
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.guidance_retry import _MALFORMED_FUNCTION_CALL_GUIDANCE, guidance_retry_stream
from mindroom.providers.pipeline.media import (
    _ANSWERED_AUDIO_MARKER,
    _FALLBACK_MARKER,
    media_fallback_projection,
    media_fallback_stream,
)
from mindroom.providers.pipeline.refusal import refusal_stream
from mindroom.providers.pipeline.request_log import RequestLog, logged_stream
from mindroom.providers.pipeline.retry import retrying_stream
from mindroom.providers.pipeline.stream_guard import _detect_period, stream_guard_stream
from mindroom.providers.pipeline.wrapped import Retry, WrappedProvider, attempts
from tests.fakes.request_sizing import PlainRequestSizing
from tests.fakes.scripted_model import Await, scripted_body
from tests.fakes.token_counter import fake_token_counter
from tests.providers.bare_adapter import drain, drain_into
from tests.providers.family_support import CLAUDE_DEPRECATION_FILTER, FAMILIES, chat_chunk
from tests.providers.golden_support import PacedBytes, Wire, pipeline_provider, sse_response

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.llm.provider import StreamEvent, TokenCounter
    from mindroom.llm.usage import ProviderCall

_PROMPT = "Use the attached image."
_FALLBACK_PROMPT = "Media was not inspected."

type _Step = StreamEvent | Exception | float | Await


_IDENTITY = ModelIdentity(id="scripted", provider="Scripted")
_CAPABILITIES = Capabilities()


@dataclass
class _ScriptedProvider(PlainRequestSizing):
    """Answer each request with the next scripted attempt; an exception step raises, a float or ``Await`` step waits.

    Unless ``sends`` is off, each attempt first reports its ``scripted_body`` as sent, so a failing step fails a
    request that was sent.
    """

    attempts: list[list[_Step]]
    identity: ModelIdentity = _IDENTITY
    capabilities: Capabilities = _CAPABILITIES
    native_history_route: None = None
    token_counter: TokenCounter = field(default_factory=fake_token_counter)
    model_params: dict[str, object] = field(default_factory=dict)
    requests: list[ModelRequest] = field(default_factory=list)
    closed: int = 0
    sends: bool = True

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        steps = self.attempts[len(self.requests) - 1]
        if self.sends:
            await request.on_send(scripted_body(self.identity, request))
        try:
            for step in steps:
                if isinstance(step, Exception):
                    raise step
                if isinstance(step, float):
                    await asyncio.sleep(step)
                    continue
                if isinstance(step, Await):
                    await step.run()
                    continue
                yield cast("StreamEvent", step)
        finally:
            self.closed += 1


def _turn(text: str = "done", usage: MessageMetrics | None = None) -> TurnCompleted:
    message = Message(role="assistant", content=text, meta=MessageMeta(model=ModelProvenance("scripted", "Scripted")))
    if usage is not None:
        message.metrics = usage
    return TurnCompleted(message=message, stop_reason="end")


def _transient(message: str = "overloaded") -> ProviderUnavailable:
    return ProviderUnavailable(message, provider="Scripted", status_code=503)


def _malformed() -> ProviderError:
    message = "Generation ended with finish reason: MALFORMED_FUNCTION_CALL"
    return ProviderError(message, provider="Scripted", code=MALFORMED_TOOL_CALL)


@pytest.fixture(autouse=True)
def _no_retry_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)


def _user(text: str = "hi", **media: object) -> Message:
    return Message(role="user", content=text, **media)


# --- Stream retry ---------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_transient_failure_before_output_is_retried_and_its_usage_carried() -> None:
    """A failed attempt's reported usage is added to the finished turn, which is marked as aggregated."""
    failed_usage = MessageMetrics(tokens=TokenCounts(input_tokens=40, output_tokens=0, total_tokens=40))
    final_usage = MessageMetrics(tokens=TokenCounts(input_tokens=42, output_tokens=12, total_tokens=54))
    inner = _ScriptedProvider(
        [
            [UsageReported(failed_usage), _transient()],
            [TextDelta("done"), UsageReported(final_usage), _turn(usage=final_usage)],
        ],
    )
    provider = WrappedProvider(inner, retrying_stream)

    events = await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 2
    assert inner.closed == 2
    reported = [event.usage for event in events if isinstance(event, UsageReported)]
    assert reported == [failed_usage, final_usage]
    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.metrics.to_dict() == {"input_tokens": 82, "output_tokens": 12, "total_tokens": 94}
    assert finished.message.meta == MessageMeta(model=ModelProvenance("scripted", "Scripted"), aggregate_usage=True)


@pytest.mark.asyncio
async def test_a_retried_turn_keeps_the_answering_attempt_s_context() -> None:
    """Counters sum across attempts, but the context the model saw is the answering attempt's, not the failed one's."""

    def usage(input_tokens: int) -> MessageMetrics:
        return MessageMetrics(
            tokens=TokenCounts(input_tokens=input_tokens, total_tokens=input_tokens),
            context=TokenCounts(input_tokens=input_tokens),
        )

    inner = _ScriptedProvider([[UsageReported(usage(40)), _transient()], [TextDelta("done"), _turn(usage=usage(90))]])
    provider = WrappedProvider(inner, retrying_stream)

    finished = (await drain(provider, ModelRequest(messages=[_user()])))[-1]

    assert isinstance(finished, TurnCompleted)
    assert finished.message.metrics.context == TokenCounts(input_tokens=90)
    assert finished.message.metrics.tokens.input_tokens == 130


@pytest.mark.asyncio
async def test_a_reissue_keeps_a_stripped_requests_budget_after_a_failure_that_carries_none() -> None:
    """A stage above the retry stage can fail a stripped request itself, such as a download that fails."""
    budget = object()
    base = ModelRequest(messages=[_user()])
    inner = _ScriptedProvider([[InvalidRequest("cannot download", provider="Scripted")], [_turn()]])
    stripped = replace(base, strip_encrypted_replay=True, retry_budget=budget)

    events = [event async for event in attempts(inner, stripped, lambda _error: Retry(base))]

    assert isinstance(events[-1], TurnCompleted)
    assert [(sent.strip_encrypted_replay, sent.retry_budget) for sent in inner.requests] == [(True, budget)] * 2


@pytest.mark.asyncio
async def test_a_transient_failure_is_reissued_after_its_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.2)
    inner = _ScriptedProvider([[_transient()], [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)
    loop = asyncio.get_running_loop()
    started = loop.time()

    await drain(provider, ModelRequest(messages=[_user()]))

    assert (len(inner.requests), loop.time() - started >= 0.2) == (2, True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("hint", "delay"), [(0.25, 0.25), (61.0, 0.0), (None, 0.0)])
async def test_a_retry_after_hint_of_at_most_a_minute_replaces_the_backoff(hint: float | None, delay: float) -> None:
    """The provider's ``Retry-After`` decides the wait, as the SDK did when it retried; a longer hint is no hint."""
    throttled = RateLimited("slow down", provider="Scripted", status_code=429, retry_after_seconds=hint)
    inner = _ScriptedProvider([[throttled], [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)
    loop = asyncio.get_running_loop()
    started = loop.time()

    with capture_logs() as logs:
        await drain(provider, ModelRequest(messages=[_user()]))

    assert [entry["delay_seconds"] for entry in logs if entry["event"] == "provider_request_retried"] == [delay]
    assert (len(inner.requests), loop.time() - started >= delay) == (2, True)


@pytest.mark.asyncio
async def test_empty_incomplete_turn_retries_uncommitted_with_carried_usage_and_fails_when_committed() -> None:
    """An uncommitted empty incomplete turn retries and carries usage; after ReasoningDelta it fails immediately."""
    first_usage = MessageMetrics(tokens=TokenCounts(input_tokens=40, output_tokens=5, total_tokens=45))
    second_usage = MessageMetrics(tokens=TokenCounts(input_tokens=60, output_tokens=8, total_tokens=68))
    empty_incomplete = TurnCompleted(
        message=Message(role="assistant", metrics=first_usage),
        stop_reason="incomplete",
        raw_stop_reason="OTHER",
    )
    inner = _ScriptedProvider(
        [
            [UsageReported(first_usage), empty_incomplete],
            [TextDelta("Recovered."), UsageReported(second_usage), _turn(text="Recovered.", usage=second_usage)],
        ],
    )
    provider = WrappedProvider(inner, retrying_stream)

    finished = (await drain(provider, ModelRequest(messages=[_user()])))[-1]

    assert isinstance(finished, TurnCompleted)
    assert (finished.message.content, len(inner.requests)) == ("Recovered.", 2)
    assert (finished.message.metrics.tokens.input_tokens, finished.message.metrics.tokens.output_tokens) == (100, 13)
    assert finished.message.meta.aggregate_usage is True

    committed_inner = _ScriptedProvider(
        [
            [
                ReasoningDelta("Thinking..."),
                TurnCompleted(
                    message=Message(role="assistant", reasoning_content="Thinking..."),
                    stop_reason="incomplete",
                    raw_stop_reason="OTHER",
                ),
            ],
            [_turn(text="Should not run.")],
        ],
    )
    committed_provider = WrappedProvider(committed_inner, retrying_stream)

    with pytest.raises(ProviderUnavailable) as raised:
        await drain(committed_provider, ModelRequest(messages=[_user()]))

    assert raised.value.provider_code == "OTHER"
    assert len(committed_inner.requests) == 1


@pytest.mark.asyncio
async def test_failure_after_visible_output_is_not_retried() -> None:
    inner = _ScriptedProvider([[TextDelta("partial"), _transient()], [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)

    with pytest.raises(ProviderUnavailable):
        await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 1


@pytest.mark.asyncio
async def test_tool_call_counts_as_visible_output() -> None:
    inner = _ScriptedProvider([[ToolCallReady({"id": "call_1"}), _transient()], [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)

    with pytest.raises(ProviderUnavailable):
        await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 1


@pytest.mark.asyncio
async def test_progress_events_are_not_visible_output() -> None:
    inner = _ScriptedProvider([[StreamProgress(), _transient()], [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)

    events = await drain(provider, ModelRequest(messages=[_user()]))

    assert (len(inner.requests), events[0]) == (2, StreamProgress())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [_transient(), 1.0],
    ids=["provider-error", "stall"],
)
async def test_a_failure_after_a_hosted_tool_committed_the_attempt_is_final(failure: Exception | float) -> None:
    """A retry could run the hosted tool again, so the stage reissues nothing, for its own stall too."""
    inner = _ScriptedProvider([[StreamProgress(commits=True), failure, _turn()], [_turn()]])
    provider = pipeline_provider(inner, idle_timeout_seconds=0.05)

    with pytest.raises(ProviderUnavailable):
        await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 1


@pytest.mark.parametrize(
    ("name", "commits"),
    [
        ("tool_search_tool_regex", False),
        ("tool_search_tool_bm25", False),
        ("tool_search_tool_result", False),
        ("tool_search_call", False),
        ("tool_search_output", False),
        ("compaction", False),
        ("web_search", True),
        ("web_fetch", True),
        ("code_execution", True),
        ("web_search_call", True),
        ("file_search_call", True),
        ("code_interpreter_call", True),
        ("image_generation_call", True),
        ("google_search", True),
    ],
)
def test_only_a_hosted_tool_that_reads_keeps_the_attempt_retryable(name: str, *, commits: bool) -> None:
    """Tool search and compaction repeat no work; every other hosted tool acts or costs, on every route."""
    assert hosted_tool_started(name) == StreamProgress(commits=commits, hosted_tool=True)


@pytest.mark.asyncio
async def test_non_retryable_failure_propagates_at_once() -> None:
    inner = _ScriptedProvider([[InvalidRequest("bad body", provider="Scripted", status_code=400)], [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)

    with pytest.raises(InvalidRequest):
        await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 1


@pytest.mark.asyncio
async def test_transient_retries_are_bounded() -> None:
    inner = _ScriptedProvider([[_transient()] for _ in range(6)])
    provider = WrappedProvider(inner, retrying_stream)

    with pytest.raises(ProviderUnavailable):
        await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 5


@pytest.mark.asyncio
async def test_silent_stream_is_retried_once_then_fails_as_stalled() -> None:
    inner = _ScriptedProvider([[1.0, _turn()], [1.0, _turn()], [_turn()]])
    provider = pipeline_provider(inner, idle_timeout_seconds=0.01)

    with pytest.raises(ProviderUnavailable, match="stalled") as info:
        await drain(provider, ModelRequest(messages=[_user()]))

    assert (info.value.status_code, info.value.code, len(inner.requests)) == (504, "stream_stalled", 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("family", "chat_delta", "keeps_alive"),
    [
        ("openai_responses", None, False),
        ("openai_chat", {}, False),
        ("openai_chat", {"reasoning_content": ""}, False),
        ("openai_chat", {"function_call": {"arguments": "x"}}, True),
        ("openai_responses", None, True),
    ],
    ids=[
        "named-sse-keepalive",
        "empty-chat-chunk",
        "empty-chat-reasoning",
        "legacy-function-call",
        "hosted-tool-progress",
    ],
)
async def test_only_semantic_openai_frames_keep_the_idle_deadline_from_expiring(
    tmp_path: Path,
    family: str,
    chat_delta: dict[str, str | dict[str, str]] | None,
    keeps_alive: bool,
) -> None:
    """A periodic frame outlasts the limit only if the wire treats it as model activity."""
    spec = FAMILIES[family]
    if chat_delta is not None:
        frame = sse_response([chat_chunk(chat_delta)]).content
    elif keeps_alive:
        progress = {
            "type": "response.web_search_call.searching",
            "item_id": "ws_1",
            "output_index": 0,
            "sequence_number": 1,
        }
        frame = sse_response([progress], named=True).content
    else:
        frame = b'event: keepalive\ndata: {"type":"keepalive"}\n\n'

    def respond(_request: httpx.Request) -> httpx.Response:
        # The train outlasts the idle limit, with no single pause close to it. No EOF is needed to detect a stall.
        body = PacedBytes([frame] * 24 + [spec.reply().content], pause_seconds=0.04)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    wire = Wire(spec.reply(), respond)
    adapter = spec.adapter(tmp_path, wire)
    request = ModelRequest(messages=[_user()])
    # Build and cache the SDK client and worker thread outside the short idle limit.
    await complete(adapter, request)
    wire.requests.clear()
    provider = pipeline_provider(adapter, idle_timeout_seconds=0.5)

    if keeps_alive:
        turn = await complete(provider, request)
        assert (turn.content, len(wire.requests)) == ("ok", 1)
    else:
        with pytest.raises(ProviderUnavailable) as raised:
            await complete(provider, request)
        assert (raised.value.status_code, raised.value.code, len(wire.requests)) == (504, STREAM_STALLED, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "retries"),
    [
        ({"message": "Upstream idle timeout exceeded", "code": "upstream_error"}, True),
        ({"code": "upstream_error"}, True),
        ({"message": "Invalid API key", "code": "upstream_error"}, False),
    ],
)
async def test_statusless_openrouter_sse_error_only_retries_transient_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: dict[str, str],
    retries: bool,
) -> None:
    monkeypatch.setattr(retry_stage, "_retry_delay_seconds", lambda _attempt: 0.0)
    spec = replace(
        FAMILIES["openai_responses"],
        config={"provider": "openrouter", "id": "openai/gpt-6-astra", "api": "responses", "api_key": "test-key"},
    )
    wire = Wire(sse_response([{"error": error}]), spec.reply())
    provider = pipeline_provider(spec.adapter(tmp_path, wire))

    request = ModelRequest(messages=[_user()])
    if retries:
        turn = await complete(provider, request)
        assert (turn.content, len(wire.requests)) == ("ok", 2)
    else:
        with pytest.raises(AuthenticationFailed, match="Invalid API key"):
            await complete(provider, request)
        assert len(wire.requests) == 1


@pytest.mark.asyncio
async def test_a_timeout_the_provider_raises_is_not_reported_as_a_stall() -> None:
    """An SDK's own timeout inside the idle limit propagates as raised instead of becoming a retried stall."""
    inner = _ScriptedProvider([[TimeoutError("read timed out")], [_turn()]])
    provider = pipeline_provider(inner, idle_timeout_seconds=60.0)

    with pytest.raises(TimeoutError, match="read timed out"):
        await drain(provider, ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 1


@pytest.mark.asyncio
async def test_a_failed_attempt_without_tokens_leaves_the_finished_turn_unmarked() -> None:
    """The finished turn's token counts stay one request's own, so they still describe its context."""
    final_usage = MessageMetrics(tokens=TokenCounts(input_tokens=42, output_tokens=12, total_tokens=54), duration=2.0)
    inner = _ScriptedProvider(
        [
            [UsageReported(MessageMetrics(duration=1.5)), _transient()],
            [UsageReported(final_usage), _turn(usage=final_usage)],
        ],
    )
    provider = WrappedProvider(inner, retrying_stream)

    events = await drain(provider, ModelRequest(messages=[_user()]))

    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.metrics.to_dict() == {
        "input_tokens": 42,
        "output_tokens": 12,
        "total_tokens": 54,
        "duration": 3.5,
    }
    assert finished.message.meta == MessageMeta(model=ModelProvenance("scripted", "Scripted"))
    assert [event.sums_attempts for event in events if isinstance(event, UsageReported)] == [False, False]


@pytest.mark.asyncio
async def test_a_request_whose_every_attempt_failed_after_billing_input_reports_usage_that_sums_attempts() -> None:
    """From the second attempt on, every report is marked, a failed attempt's partial one forwarded as final too.

    A consumer that keeps the usage of a request cut off this way therefore reads it as no single request's.
    """
    started = MessageMetrics(tokens=TokenCounts(input_tokens=700, total_tokens=700))
    inner = _ScriptedProvider([[UsageReported(started, final=False), _transient()] for _ in range(5)])
    provider = WrappedProvider(inner, retrying_stream)
    events: list[StreamEvent] = []

    with pytest.raises(ProviderUnavailable):
        await drain_into(events, provider, ModelRequest(messages=[_user()]))

    reports = [event for event in events if isinstance(event, UsageReported)]
    marks = [(event.final, event.sums_attempts) for event in reports]
    assert marks == [(False, False), (True, False), *[(False, True), (True, True)] * 3, (False, True)]
    received = ReportedUsage()
    for event in reports:
        received.observe(event)
    assert received.received is not None
    assert (received.received.tokens.input_tokens, received.sums_attempts) == (3500, True)


@pytest.mark.asyncio
async def test_usage_that_sums_attempts_stays_marked_when_an_outer_stage_forwards_it_again() -> None:
    """A media retry forwards the failed attempt's partial report again unmarked, as its own first attempt's usage.

    The request's reports already sum the transient retry's two attempts by then, so a consumer keeps the mark it read.
    """
    started = MessageMetrics(tokens=TokenCounts(input_tokens=700, total_tokens=700))
    image_rejection = InvalidRequest(
        "This model does not support image input",
        provider="Scripted",
        status_code=400,
    )
    rejection = InvalidRequest("The request was rejected", provider="Scripted", status_code=400)
    inner = _ScriptedProvider(
        [
            [UsageReported(started, final=False), _transient()],
            [UsageReported(started, final=False), image_rejection],
            [rejection],
        ],
    )
    events: list[StreamEvent] = []

    with pytest.raises(InvalidRequest, match="rejected"):
        await drain_into(events, pipeline_provider(inner), ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    assert len(inner.requests) == 3
    received = ReportedUsage()
    for event in events:
        received.observe(event)
    assert received.received is not None
    assert (received.received.tokens.input_tokens, received.sums_attempts) == (1400, True)


# --- Media fallback -------------------------------------------------------------------------------------------


def _image(image_id: str = "image-1") -> Image:
    return Image(id=image_id, content=b"\x89PNG\r\n\x1a\n0000", mime_type="image/png")


@pytest.mark.asyncio
async def test_media_the_route_omits_is_replaced_by_the_fallback_note() -> None:
    inner = _ScriptedProvider([[_turn()]], capabilities=Capabilities(omitted_media=frozenset({"audio"})))
    provider = WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))
    audio = Audio(content=b"RIFF", mime_type="audio/wav")

    await drain(provider, ModelRequest(messages=[_user(_PROMPT, audio=[audio], images=[_image()])]))

    sent = inner.requests[0].messages[0]
    assert sent.audio is None
    assert sent.images == [_image()]
    assert sent.content == f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}"


@pytest.mark.asyncio
async def test_rejected_media_is_removed_for_one_retry_and_remembered_for_the_route() -> None:
    rejection = InvalidRequest("This model does not support image input", provider="Scripted", status_code=400)
    inner = _ScriptedProvider(
        [[UsageReported(MessageMetrics(tokens=TokenCounts(input_tokens=5))), rejection], [_turn()], [_turn()]],
    )
    provider = WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()])])

    events = await drain(provider, request)

    retried = inner.requests[1].messages[0]
    assert (retried.images, retried.content) == (None, f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}")
    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.metrics.tokens.input_tokens == 5
    assert finished.message.meta.aggregate_usage is True
    # The capability gap is learned, so the next request leaves the image out up front.
    await drain(provider, request)
    assert len(inner.requests) == 3
    assert inner.requests[2].messages[0].images is None


@pytest.mark.asyncio
async def test_a_media_free_retry_that_is_rejected_too_ends_the_request() -> None:
    rejection = InvalidRequest("This model does not support image input", provider="Scripted", status_code=400)
    inner = _ScriptedProvider([[rejection], [rejection], [_turn()]])
    provider = WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))

    with pytest.raises(InvalidRequest):
        await drain(provider, ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    assert len(inner.requests) == 2


@pytest.mark.asyncio
async def test_input_specific_rejection_retries_without_learning() -> None:
    """The retry's usage describes a request without the image, so its answer is marked as another request's."""
    rejection = InvalidRequest("Image exceeds 5 MB maximum", provider="Scripted", status_code=400)
    inner = _ScriptedProvider([[rejection], [_turn()], [_turn()]])
    provider = WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()])])

    retried = (await drain(provider, request))[-1]
    sent_as_asked = (await drain(provider, request))[-1]

    assert inner.requests[1].messages[0].images is None
    assert inner.requests[2].messages[0].images == [_image()]
    assert [sent.force_fresh_allowance for sent in inner.requests] == [False, True, False]
    assert isinstance(retried, TurnCompleted)
    assert isinstance(sent_as_asked, TurnCompleted)
    assert retried.message.meta.attempt_rewritten is True
    assert sent_as_asked.message.meta.attempt_rewritten is False


@pytest.mark.asyncio
async def test_a_plain_retry_resends_the_request_and_marks_nothing() -> None:
    inner = _ScriptedProvider([*([_transient()] for _ in range(3)), [_turn()]])
    provider = WrappedProvider(inner, retrying_stream)

    finished = (await drain(provider, ModelRequest(messages=[_user()])))[-1]

    assert [sent.force_fresh_allowance for sent in inner.requests] == [False, True, True, True]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.meta.attempt_rewritten is False


@pytest.mark.asyncio
async def test_retry_returning_to_original_request_is_not_marked_rewritten() -> None:
    request = ModelRequest(messages=[_user()])
    rewritten = replace(request, messages=[_user("corrective prompt")])
    retries = iter((Retry(rewritten), Retry(request)))
    inner = _ScriptedProvider([[_transient()], [_transient()], [_turn()]])
    provider = WrappedProvider(inner, partial(attempts, retry=lambda _error: next(retries)))

    finished = (await drain(provider, request))[-1]

    assert [sent.messages for sent in inner.requests] == [request.messages, rewritten.messages, request.messages]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.meta.attempt_rewritten is False


@pytest.mark.asyncio
async def test_reconnect_reissue_must_check_fresh_allowance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = resolve_primary_runtime_paths(storage_path=tmp_path, process_env={})
    monkeypatch.setattr(connectivity_stage, "_probe_homeserver_reachable", AsyncMock(return_value=False))
    wait = AsyncMock(return_value=True)
    monkeypatch.setattr(connectivity_stage, "_wait_for_reconnect", wait)
    error = ProviderUnavailable("Disconnected", provider="Scripted", code=CONNECTION_ERROR)
    inner = _ScriptedProvider([[error], [_turn()]])
    stage = partial(connectivity_stage.connectivity_retry_stream, runtime_paths=paths)
    request = ModelRequest(messages=[_user()], overrides=RequestOverrides(wait_for_connectivity=True))

    finished = (await drain(WrappedProvider(inner, stage), request))[-1]

    wait.assert_awaited_once()
    assert [sent.force_fresh_allowance for sent in inner.requests] == [False, True]
    assert isinstance(finished, TurnCompleted)


@pytest.mark.asyncio
async def test_a_learned_media_limit_changes_the_size_and_identity_of_a_request() -> None:
    """Once the route learned its model rejects images, a request sizes the note it sends instead, under a new key."""
    rejection = InvalidRequest("This model does not support image input", provider="Scripted", status_code=400)
    inner = _ScriptedProvider([[rejection], [_turn()]], identity=replace(_IDENTITY, endpoint="http://learning/v1"))
    provider = WrappedProvider(
        inner,
        partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT),
        media_fallback_projection(_FALLBACK_PROMPT),
    )
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()])])
    size, key = provider.request_tokens(request), provider.context_key(request)

    await drain(provider, request)

    assert provider.context_key(request) != key
    assert provider.request_tokens(request) < size
    assert provider.request_tokens(request) == inner.request_tokens(
        ModelRequest(messages=[_user(f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}")]),
    )


@pytest.mark.asyncio
async def test_a_payload_rejection_retries_without_learning() -> None:
    """A 413 proves nothing about the model, even when its text names a capability gap."""
    rejection = classify_provider_error(
        "This model does not support image input",
        provider="Scripted",
        status_code=413,
    )
    inner = _ScriptedProvider([[rejection], [_turn()], [_turn()]])
    provider = WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()])])

    await drain(provider, request)
    await drain(provider, request)

    assert inner.requests[1].messages[0].images is None
    assert inner.requests[2].messages[0].images == [_image()]


@pytest.mark.asyncio
@pytest.mark.filterwarnings(CLAUDE_DEPRECATION_FILTER)
@pytest.mark.parametrize(
    ("family", "message"),
    [
        ("gemini", "Audio input is not supported - hint: if this is unexpected, you may need to provide the mmproj"),
        ("anthropic", "Failed to load image or audio file"),
        ("openai_chat", "Failed to load image or audio file"),
    ],
)
async def test_hosted_media_500_does_not_opt_out_of_transient_retry(
    tmp_path: Path,
    family: str,
    message: str,
) -> None:
    wire = Wire(httpx.Response(500, json={"error": {"message": message, "code": 500, "type": "server_error"}}))
    adapter = FAMILIES[family].adapter(tmp_path, wire)

    with pytest.raises(ProviderUnavailable):
        await drain(adapter, ModelRequest(messages=[_user(images=[_image()])]))


@pytest.mark.asyncio
async def test_audio_rejection_preserves_viewed_image_and_learns_only_audio() -> None:
    rejection = InvalidRequest("No endpoints found that support input audio", provider="Scripted", status_code=404)
    inner = _ScriptedProvider([[rejection], [_turn()], [_turn()]])
    viewed = _image(f"{VIEWED_IMAGE_ID_PREFIX}att-1")
    receipt = json.dumps({"view_status": "ready", "attachment_id": "att-1"})
    request = ModelRequest(
        messages=[
            _user("Earlier voice message", audio=[_CLIP]),
            Message(role="tool", tool_call_id="call_1", content=receipt),
            _user("Viewed image follows.", images=[viewed]),
        ],
    )

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    for attempt in inner.requests[1:]:
        assert attempt.messages[0].audio is None
        assert _FALLBACK_MARKER in attempt.messages[0].content
        assert attempt.messages[1].content == receipt
        assert attempt.messages[2].images == [viewed]
        assert attempt.messages[2].content == "Viewed image follows."
    assert request.messages[0].audio == [_CLIP]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "removed"),
    [
        ("This model does not support audio input", "audio"),
        ("Audio inputs are not supported", "audio"),
        ("This model doesn't support images", "image"),
        ("This model does not support vision", "image"),
        ("No endpoints found that support input video", "video"),
        ("File input is not supported", "file"),
        ("This model does not support pdf input", "file"),
        ("Document inputs are not supported", "file"),
        ("This model does not support audio input; images are supported", "audio"),
    ],
)
async def test_named_media_kind_aliases_retry_and_learn_only_that_kind(error: str, removed: str) -> None:
    inner = _ScriptedProvider([[_rejection(message=error)], [_turn()], [_turn()]])
    video = Video(content=b"video", mime_type="video/mp4")
    request = ModelRequest(messages=[_user(images=[_image()], audio=[_CLIP], files=[_REPORT], videos=[video])])
    expected = {
        "image": None if removed == "image" else [_image()],
        "audio": None if removed == "audio" else [_CLIP],
        "file": None if removed == "file" else [_REPORT],
        "video": None if removed == "video" else [video],
    }

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    for attempt in inner.requests[1:]:
        message = attempt.messages[0]
        assert {
            "image": message.images,
            "audio": message.audio,
            "file": message.files,
            "video": message.videos,
        } == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "rejects_files"),
    [
        ("Audio and video inputs are not supported", False),
        ("Audio or video inputs are not supported", False),
        ("Audio, video and file inputs are not supported", True),
        ("Audio, video, and files are not supported; images are supported", True),
        ("No endpoints found that support input audio and video", False),
        ("No endpoints found that support input audio, video and file", True),
        ("This model does not support audio or video inputs; images are supported", False),
        ("Images are supported, but audio and video inputs are not supported", False),
    ],
)
async def test_coordinated_media_rejection_preserves_images_and_learns_all_rejected_kinds(
    error: str,
    rejects_files: bool,
) -> None:
    """A coordinated unsupported clause removes and teaches every named kind, not unrelated supported kinds."""
    inner = _ScriptedProvider([[_rejection(message=error)], [_turn()], [_turn()]])
    video = Video(content=b"video", mime_type="video/mp4")
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()], audio=[_CLIP], videos=[video], files=[_REPORT])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    for attempt in inner.requests[1:]:
        message = attempt.messages[0]
        assert message.images == [_image()]
        assert message.audio is None
        assert message.videos is None
        assert message.files == (None if rejects_files else [_REPORT])
        assert message.content == f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        "This model does not support audio and images are supported",
        "This model does not support audio, images are supported",
    ],
)
async def test_affirmative_clause_after_unsupported_kind_keeps_its_kind(error: str) -> None:
    """A kind that starts its own "are supported" clause is not part of the unsupported list."""
    inner = _ScriptedProvider([[_rejection(message=error)], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()], audio=[_CLIP])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    for attempt in inner.requests[1:]:
        assert attempt.messages[0].images == [_image()]
        assert attempt.messages[0].audio is None


@pytest.mark.asyncio
async def test_kind_retry_failure_uses_backstop_without_learning_unrelated_images() -> None:
    inner = _ScriptedProvider(
        [
            [_rejection(message="No endpoints found that support input audio")],
            [_rejection(message="Invalid request")],
            [_turn()],
            [_turn()],
        ],
    )
    request = ModelRequest(messages=[_user(images=[_image()], audio=[_CLIP])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert [(r.messages[0].images, r.messages[0].audio) for r in inner.requests] == [
        ([_image()], [_CLIP]),
        ([_image()], None),
        (None, None),
        ([_image()], None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["Invalid request", "This is not a multimodal model"])
async def test_unnamed_media_errors_strip_all_without_learning(error: str) -> None:
    inner = _ScriptedProvider([[_rejection(message=error)], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(images=[_image()], audio=[_CLIP])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert (inner.requests[1].messages[0].images, inner.requests[1].messages[0].audio) == (None, None)
    assert (inner.requests[2].messages[0].images, inner.requests[2].messages[0].audio) == ([_image()], [_CLIP])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection",
    [
        InvalidRequest("This model does not support audio input", provider="Scripted", status_code=413),
        ContextWindowExceeded("This model does not support audio input", provider="Scripted"),
        InvalidRequest("Audio exceeds size limit; does not support audio input", provider="Scripted"),
        InvalidRequest("Unsupported MIME type; does not support audio input", provider="Scripted"),
        InvalidRequest("Invalid audio; model does not support images", provider="Scripted"),
        InvalidRequest("This is not a multimodal model", provider="Scripted"),
        InvalidRequest("This is only supported by certain models", provider="Scripted"),
    ],
)
async def test_media_learning_requires_a_named_capability_gap_not_an_input_error(rejection: ProviderError) -> None:
    inner = _ScriptedProvider([[rejection], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(audio=[_CLIP])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert inner.requests[1].messages[0].audio is None
    assert inner.requests[2].messages[0].audio == [_CLIP]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "removed", "learn_audio"),
    [
        ("Unsupported file", {"file"}, False),
        ("Unsupported image type", {"image"}, False),
        ("This model does not support image/jpeg", {"image"}, False),
        ("This model does not support audio/mpeg", {"audio"}, False),
        ("application/pdf is not supported", {"file"}, False),
        ("This model does not support image/jpeg and audio is supported", {"image"}, False),
        ("This model does not support audio and image/jpeg", {"audio", "image"}, True),
        ("This model does not support audio; application/pdf is not supported", {"audio", "file"}, True),
        ("This model does not support application/pdf and audio", {"file", "audio"}, False),
        ("audio and image/jpeg are not supported", {"audio", "image"}, False),
        (
            "This model does not support application/pdf, audio and images are supported",
            {"file", "audio", "image"},
            False,
        ),
        ("This model does not support application/pdf, and audio must be WAV", {"file", "audio"}, False),
        ("audio and image/jpeg are not supported together", {"audio", "image"}, False),
        pytest.param(
            "does not support image".rjust(webp_stage.MAX_SCANNED_ERROR_CHARS) + "/jpeg",
            {"image"},
            False,
            id="cut-before-slash",
        ),
        pytest.param(
            "does not support image/".rjust(webp_stage.MAX_SCANNED_ERROR_CHARS) + "jpeg",
            {"image"},
            False,
            id="cut-after-slash",
        ),
        pytest.param(
            "does not support application/pdf".rjust(webp_stage.MAX_SCANNED_ERROR_CHARS) + " and audio",
            {"file", "audio"},
            False,
            id="list-member-after-cutoff",
        ),
    ],
)
async def test_unsupported_payload_retries_only_named_kinds_without_learning_subtypes(
    error: str,
    removed: set[str],
    learn_audio: bool,
) -> None:
    inner = _ScriptedProvider([[_rejection(message=error)], [_turn()], [_turn()]])
    provider = _fallback_stage(inner)
    original = _user(
        images=[Image(content=b"\xff\xd8\xff", mime_type="image/jpeg")],
        audio=[Audio(content=b"ID3", mime_type="audio/mpeg")],
        files=[_REPORT],
    )
    new = _user(
        images=[_image("att_new_png")],
        audio=[replace(_CLIP, id="att_new_wav")],
        files=[File(id="att_new_text", content="notes", filename="notes.txt", mime_type="text/plain")],
    )

    await drain(provider, ModelRequest(messages=[original]))
    await drain(provider, ModelRequest(messages=[new]))

    first, retry, subsequent = inner.requests
    assert first.messages == [original]
    assert retry.messages[0].images == (None if "image" in removed else original.images)
    assert retry.messages[0].audio == (None if "audio" in removed else original.audio)
    assert retry.messages[0].files == (None if "file" in removed else original.files)
    assert subsequent.messages[0].images == new.images
    assert subsequent.messages[0].audio == (None if learn_audio else new.audio)
    assert subsequent.messages[0].files == new.files


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        "Audio and video inputs are not supported together",
        "This model does not support audio and video in the same request",
        "In the same request, audio and video inputs are not supported",
        "Audio input is not supported with video",
        "Video input is not supported with WebP",
    ],
)
async def test_media_combination_rejection_is_not_a_route_limit(error: str) -> None:
    inner = _ScriptedProvider([[_rejection(message=error)], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(images=[_image()], audio=[_CLIP], videos=[Video(content=b"video")])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert inner.requests[1].messages[0].images == request.messages[0].images
    assert (inner.requests[1].messages[0].audio, inner.requests[1].messages[0].videos) != (
        request.messages[0].audio,
        request.messages[0].videos,
    )
    assert inner.requests[2].messages == request.messages


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["failed", "visible", "closed", "cancelled"])
async def test_unsuccessful_kind_retry_does_not_teach_capabilities(end: str) -> None:
    rejection = _rejection(message="This model does not support audio input")
    waiting = asyncio.Event()

    async def wait_for_cancellation() -> None:
        waiting.set()
        await asyncio.Event().wait()

    steps: list[_Step] = [TextDelta("partial")] if end != "failed" else []
    if end == "cancelled":
        steps = [Await(wait_for_cancellation)]
    elif end != "closed":
        steps.append(_transient())
    inner = _ScriptedProvider([[rejection], steps, [_turn()]])
    request = ModelRequest(messages=[_user(images=[_image()], audio=[_CLIP])])
    provider = _fallback_stage(inner)

    if end == "cancelled":
        task = asyncio.create_task(drain(provider, request))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif end == "closed":
        stream = provider.stream(request)
        assert isinstance(await anext(stream), TextDelta)
        await stream.aclose()
    else:
        with pytest.raises(ProviderError):
            await drain(provider, request)
    await drain(provider, request)

    assert inner.requests[-1].messages[0].images == [_image()]
    assert inner.requests[-1].messages[0].audio == [_CLIP]


@pytest.mark.asyncio
async def test_a_learned_media_limit_stays_with_its_endpoint() -> None:
    """The same model id behind another endpoint keeps sending the media one endpoint rejected."""
    rejection = InvalidRequest("This model does not support image input", provider="Scripted", status_code=400)
    first = _ScriptedProvider([[rejection], [_turn()]], identity=replace(_IDENTITY, endpoint="http://one/v1"))
    other = _ScriptedProvider([[_turn()]], identity=replace(_IDENTITY, endpoint="http://two/v1"))
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()])])

    await drain(WrappedProvider(first, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT)), request)
    await drain(WrappedProvider(other, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT)), request)

    assert other.requests[0].messages[0].images == [_image()]


@pytest.mark.asyncio
async def test_a_rejection_after_a_hosted_tool_committed_the_attempt_is_not_resent_without_media() -> None:
    rejection = InvalidRequest("This model does not support image input", provider="Scripted", status_code=400)
    inner = _ScriptedProvider([[StreamProgress(commits=True), rejection], [_turn()]])
    provider = WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))

    with pytest.raises(InvalidRequest):
        await drain(provider, ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    assert len(inner.requests) == 1


@pytest.mark.asyncio
async def test_retryable_failures_and_visible_output_are_not_media_retries() -> None:
    transient = _ScriptedProvider([[_transient()]])
    visible = _ScriptedProvider(
        [[TextDelta("partial"), InvalidRequest("This model does not support image input", provider="x")]],
    )
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image()])])

    for inner in (transient, visible):
        with pytest.raises(ProviderError):
            await drain(WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt="x")), request)
        assert len(inner.requests) == 1


@pytest.mark.asyncio
async def test_removed_viewed_image_marks_its_receipt_unsupported() -> None:
    receipt = json.dumps({"view_status": "ready", "attachment_id": "att-1"})
    messages = [
        Message(
            role="assistant",
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {"name": "attachment", "arguments": "{}"}},
            ],
        ),
        Message(role="tool", tool_call_id="call_1", content=receipt),
        _user("Viewed image follows.", images=[_image(f"{VIEWED_IMAGE_ID_PREFIX}att-1")]),
    ]
    inner = _ScriptedProvider([[_turn()]], capabilities=Capabilities(omitted_media=frozenset({"image"})))

    await drain(
        WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt="x")),
        ModelRequest(messages=messages),
    )

    tool_result = json.loads(inner.requests[0].messages[1].content)
    assert tool_result["view_status"] == "unsupported"
    assert messages[1].content == receipt


# --- Media the rejection names --------------------------------------------------------------------------------

_REPORT = File(id="att_report", content=b"%PDF-1.4", filename="report.pdf", mime_type="application/pdf")
_CLIP = Audio(id="att_clip", content=b"RIFF", mime_type="audio/wav")


def _rejection(*rejected: str, message: str = "Unsupported media") -> InvalidRequest:
    return InvalidRequest(message, provider="Scripted", status_code=400, rejected_media=frozenset(rejected))


def _media_request() -> ModelRequest:
    """A prompt with two images, a file, and a clip, after a turn without media."""
    return ModelRequest(
        messages=[
            _user("Earlier"),
            _user(_PROMPT, images=[_image("att_photo"), _image("att_scan")], files=[_REPORT], audio=[_CLIP]),
        ],
    )


def _sent(messages: list[Message]) -> list[tuple[object, ...]]:
    """What a request's messages send: each one's role, content, and media."""
    return [(item.role, item.content, item.images, item.audio, item.videos, item.files) for item in messages]


# What the media-free retry sends for ``_media_request``, as the stage sent it before rejections named media.
_MEDIA_FREE = [
    ("user", "Earlier", None, None, None, None),
    ("user", f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}", None, None, None, None),
]


def _fallback_stage(inner: _ScriptedProvider) -> WrappedProvider:
    return WrappedProvider(inner, partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT))


@pytest.mark.asyncio
async def test_a_rejection_that_names_some_media_retries_without_only_those_and_names_them() -> None:
    inner = _ScriptedProvider([[_rejection("att_photo", "att_report")], [_turn()]])

    await drain(_fallback_stage(inner), _media_request())

    earlier, retried = inner.requests[1].messages
    assert _sent([earlier]) == _MEDIA_FREE[:1]
    assert (retried.images, retried.files, retried.audio) == ([_image("att_scan")], None, [_CLIP])
    named = "Not sent: image (att_photo), report.pdf (att_report)."
    assert retried.content == f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{named}\n{_FALLBACK_PROMPT}"
    assert len(inner.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejected",
    [(), ("att_photo", "att_scan", "att_report", "att_clip"), ("att_unsent",)],
    ids=["names-none", "names-all", "names-only-unsent-media"],
)
async def test_a_rejection_that_names_no_part_of_the_media_retries_without_any_of_it(rejected: tuple[str, ...]) -> None:
    """The retry is the media-free request the stage always sent, byte for byte, note included."""
    inner = _ScriptedProvider([[_rejection(*rejected)], [_turn()]])

    await drain(_fallback_stage(inner), _media_request())

    assert _sent(inner.requests[1].messages) == _MEDIA_FREE
    assert len(inner.requests) == 2


@pytest.mark.asyncio
async def test_explicitly_rejected_items_take_precedence_over_a_named_kind() -> None:
    rejection = _rejection(
        "att_photo",
        "att_scan",
        "att_report",
        "att_clip",
        message="This model does not support image input",
    )
    inner = _ScriptedProvider([[rejection], [_turn()]])

    await drain(_fallback_stage(inner), _media_request())

    assert _sent(inner.requests[1].messages) == _MEDIA_FREE


@pytest.mark.asyncio
async def test_a_request_too_large_for_the_window_retries_without_any_media_whatever_it_names() -> None:
    """Only a rejected request body names its parts; a request that does not fit shrinks as a whole."""
    too_large = ContextWindowExceeded(
        "Request too large",
        provider="Scripted",
        status_code=413,
        rejected_media=frozenset({"att_photo"}),
    )
    inner = _ScriptedProvider([[too_large], [_turn()]])

    await drain(_fallback_stage(inner), _media_request())

    assert _sent(inner.requests[1].messages) == _MEDIA_FREE


@pytest.mark.asyncio
async def test_retries_keep_narrowing_against_the_latest_attempt() -> None:
    """Successive item and kind rejections leave the good image, and no removed media is resent."""
    inner = _ScriptedProvider(
        [
            [_rejection("att_photo")],
            [_rejection("att_photo", "att_report")],
            [_rejection(message="Audio input is not supported by this model.")],
            [_turn()],
            [_turn()],
        ],
    )
    request = _media_request()
    original = request.messages[1].to_dict()
    provider = _fallback_stage(inner)

    await drain(provider, request)
    await drain(provider, request)

    sent = [attempt.messages[1] for attempt in inner.requests]
    assert [(r.images, r.files, r.audio) for r in sent] == [
        ([_image("att_photo"), _image("att_scan")], [_REPORT], [_CLIP]),
        ([_image("att_scan")], [_REPORT], [_CLIP]),
        ([_image("att_scan")], None, [_CLIP]),
        ([_image("att_scan")], None, None),
        ([_image("att_photo"), _image("att_scan")], [_REPORT], None),
    ]
    assert sent[3].content == (
        f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n"
        f"Not sent: image (att_photo), audio (att_clip), report.pdf (att_report).\n{_FALLBACK_PROMPT}"
    )
    assert request.messages[1].to_dict() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", [(), ("att_photo",)], ids=["unattributed", "already-removed"])
async def test_non_progressing_narrowing_uses_the_media_free_backstop(rejected: tuple[str, ...]) -> None:
    inner = _ScriptedProvider([[_rejection("att_photo")], [_rejection(*rejected)], [_turn()]])

    await drain(_fallback_stage(inner), _media_request())

    assert len(inner.requests) == 3
    retried = inner.requests[2].messages[1]
    assert (retried.images, retried.files, retried.audio) == (None, None, None)
    assert retried.content == (
        f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n"
        f"Not sent: image (att_photo), image (att_scan), audio (att_clip), report.pdf (att_report).\n{_FALLBACK_PROMPT}"
    )


@pytest.mark.asyncio
async def test_a_third_rejection_ends_the_request() -> None:
    inner = _ScriptedProvider([[_rejection("att_photo")], [_rejection()], [_rejection()], [_turn()]])

    with pytest.raises(InvalidRequest):
        await drain(_fallback_stage(inner), _media_request())

    assert len(inner.requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _transient(),
        ProviderError("You exceeded your current quota", provider="Scripted", code=QUOTA_EXHAUSTED),
    ],
    ids=["retryable", "quota"],
)
async def test_a_named_retry_ends_at_a_failure_the_media_cannot_have_caused(failure: ProviderError) -> None:
    inner = _ScriptedProvider([[_rejection("att_photo")], [failure], [_turn()]])

    with pytest.raises(ProviderError) as raised:
        await drain(_fallback_stage(inner), _media_request())

    assert raised.value is failure
    assert len(inner.requests) == 2


@pytest.mark.asyncio
async def test_a_named_retry_that_answers_teaches_the_route_nothing() -> None:
    """Removing one image while another succeeds cannot establish an image capability gap."""
    gap = "This model does not support image input"
    inner = _ScriptedProvider([[_rejection("att_photo", message=gap)], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image("att_photo"), _image("att_scan")])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert inner.requests[1].messages[0].images == [_image("att_scan")]
    assert inner.requests[2].messages[0].images == [_image("att_photo"), _image("att_scan")]


@pytest.mark.asyncio
async def test_a_capability_gap_is_learned_once_the_media_free_backstop_answers() -> None:
    gap = "This model does not support image input"
    inner = _ScriptedProvider([[_rejection("att_photo", message=gap)], [_rejection(message=gap)], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(_PROMPT, images=[_image("att_photo"), _image("att_scan")])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert [len(attempt.messages[0].images or ()) for attempt in inner.requests] == [2, 1, 0, 0]
    assert len(inner.requests) == 4


@pytest.mark.asyncio
async def test_openrouters_missing_audio_endpoint_is_learned() -> None:
    """OpenRouter names the gap as no endpoint supporting input audio, so the next request leaves the audio out."""
    gap = InvalidRequest("No endpoints found that support input audio", provider="Scripted", status_code=404)
    inner = _ScriptedProvider([[gap], [_turn()], [_turn()]])
    request = ModelRequest(messages=[_user(_PROMPT, audio=[_CLIP])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert [attempt.messages[0].audio for attempt in inner.requests] == [[_CLIP], None, None]


@pytest.mark.asyncio
async def test_a_named_retry_leaves_the_media_the_route_omits_out_and_names_it_too() -> None:
    """Media the route never takes stays out of the named retry, and the one note names it beside the rejected item."""
    inner = _ScriptedProvider(
        [[_rejection("att_photo")], [_turn()]],
        capabilities=Capabilities(omitted_media=frozenset({"audio"})),
    )

    await drain(_fallback_stage(inner), _media_request())

    sent = inner.requests[0].messages[1]
    assert (sent.audio, sent.content) == (None, f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}")
    retried = inner.requests[1].messages[1]
    assert (retried.audio, retried.images, retried.files) == (None, [_image("att_scan")], [_REPORT])
    named = "Not sent: image (att_photo), audio (att_clip)."
    assert retried.content == f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{named}\n{_FALLBACK_PROMPT}"


@pytest.mark.asyncio
async def test_a_named_viewed_image_removes_every_image_and_marks_the_receipts() -> None:
    """A viewed image's receipt cannot be told apart from the others', so naming one leaves every image out."""
    receipt = json.dumps({"view_status": "ready", "attachment_id": "att-1"})
    viewed = _image(f"{VIEWED_IMAGE_ID_PREFIX}1")
    messages = [
        Message(
            role="assistant",
            tool_calls=[
                {"id": "call_1", "type": "function", "function": {"name": "attachment", "arguments": "{}"}},
            ],
        ),
        Message(role="tool", tool_call_id="call_1", content=receipt),
        _user("Viewed image follows.", images=[viewed, _image("att_photo")], files=[_REPORT]),
    ]
    inner = _ScriptedProvider([[_rejection(viewed.id)], [_turn()]])

    await drain(_fallback_stage(inner), ModelRequest(messages=messages))

    retried = inner.requests[1].messages
    assert json.loads(retried[1].content)["view_status"] == "unsupported"
    assert (retried[2].images, retried[2].files) == (None, [_REPORT])
    named = "Not sent: image, image (att_photo)."
    assert retried[2].content == f"Viewed image follows.\n\n{_FALLBACK_MARKER}\n{named}\n{_FALLBACK_PROMPT}"


@pytest.mark.asyncio
async def test_the_note_names_each_removed_item_by_its_file_name_or_kind() -> None:
    """Only stored attachments' ids, which ``get_attachment`` takes, appear beside the label."""
    unnamed = File(id="tool-file", content=b"data")
    clip = Audio(id="generated-clip", content=b"RIFF", mime_type="audio/wav")
    message = _user(_PROMPT, images=[_image("att_photo")], files=[_REPORT, unnamed], audio=[clip, _CLIP])
    inner = _ScriptedProvider([[_rejection("tool-file", "generated-clip", "att_report")], [_turn()]])

    await drain(_fallback_stage(inner), ModelRequest(messages=[message]))

    retried = inner.requests[1].messages[0]
    named = "Not sent: audio, report.pdf (att_report), file."
    assert retried.content == f"{_PROMPT}\n\n{_FALLBACK_MARKER}\n{named}\n{_FALLBACK_PROMPT}"
    assert (retried.images, retried.files, retried.audio) == ([_image("att_photo")], None, [_CLIP])


def _tool_call_assistant(call_id: str) -> Message:
    return Message(
        role="assistant",
        tool_calls=[{"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
    )


@pytest.mark.asyncio
async def test_answered_audio_drops_after_an_assistant_message_and_stays_byte_stable() -> None:
    """Request 1 keeps audio; after any assistant message it is replaced by a stable note while other media stay."""
    inner = _ScriptedProvider([[_turn()], [_turn()], [_turn()]])
    provider = WrappedProvider(
        inner,
        partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT),
        media_fallback_projection(_FALLBACK_PROMPT),
    )
    voice = _user("Voice transcript", audio=[_CLIP], images=[_image("att_photo")], files=[_REPORT])
    req_1 = ModelRequest(messages=[voice])
    req_2 = ModelRequest(
        messages=[voice, _tool_call_assistant("call_1"), Message(role="tool", tool_call_id="call_1", content="ok")],
    )
    req_3 = ModelRequest(
        messages=[
            *req_2.messages,
            _tool_call_assistant("call_2"),
            Message(role="tool", tool_call_id="call_2", content="done"),
        ],
    )

    for request in (req_1, req_2, req_3):
        await drain(provider, request)

    first, second, third = (sent.messages[0] for sent in inner.requests)
    assert (first.audio, first.content, first.images, first.files) == (
        [_CLIP],
        "Voice transcript",
        [_image("att_photo")],
        [_REPORT],
    )
    assert (second.audio, second.images, second.files) == (None, [_image("att_photo")], [_REPORT])
    assert isinstance(second.content, str)
    assert second.content.startswith(f"Voice transcript\n\n{_ANSWERED_AUDIO_MARKER}\nNot sent: audio (att_clip).\n")
    assert 'attachment(action="get", attachment_id=..., view=True)' in second.content
    assert _FALLBACK_MARKER not in second.content
    assert (third.audio, third.content, third.images, third.files) == (
        second.audio,
        second.content,
        second.images,
        second.files,
    )
    # Stored message is untouched and the projection sizes the dropped audio without its media allowance.
    assert (voice.audio, voice.content) == ([_CLIP], "Voice transcript")
    assert provider.request_tokens(req_2) == inner.request_tokens(ModelRequest(messages=inner.requests[1].messages))
    assert provider.request_tokens(req_2) < inner.request_tokens(req_2)


@pytest.mark.asyncio
async def test_unanswered_later_audio_is_kept_while_earlier_answered_audio_is_omitted() -> None:
    inner = _ScriptedProvider([[_turn()]])
    later_clip = Audio(id="att_later", content=b"RIFF later", mime_type="audio/wav")
    unnamed_clip = Audio(id="temp-clip", content=b"RIFF temp", mime_type="audio/wav")
    request = ModelRequest(
        messages=[
            _user("First voice", audio=[_CLIP]),
            Message(role="user", content=[{"type": "text", "text": "Second voice"}], audio=[unnamed_clip]),
            Message(role="assistant", content="Heard both."),
            _user("Follow-up voice", audio=[later_clip]),
        ],
    )

    await drain(_fallback_stage(inner), request)

    sent = inner.requests[0].messages
    assert sent[0].audio is None
    assert "Not sent: audio (att_clip)." in str(sent[0].content)
    assert sent[1].audio is None
    assert isinstance(sent[1].content, list)
    assert "Not sent: audio." in sent[1].content[-1]["text"]
    assert (sent[3].audio, sent[3].content) == ([later_clip], "Follow-up voice")


@pytest.mark.asyncio
async def test_audio_omitting_and_learned_routes_keep_one_unchanged_fallback_note() -> None:
    """Routes that omit or learned to reject audio never emit a double note or change the note across turns."""
    omitted_inner = _ScriptedProvider(
        [[_turn()], [_turn()]],
        capabilities=Capabilities(omitted_media=frozenset({"audio"})),
    )
    omitted = _fallback_stage(omitted_inner)
    voice = _user("Voice transcript", audio=[_CLIP])
    follow_up = ModelRequest(
        messages=[voice, _tool_call_assistant("call_1"), Message(role="tool", tool_call_id="call_1", content="ok")],
    )

    await drain(omitted, ModelRequest(messages=[voice]))
    await drain(omitted, follow_up)

    expected = f"Voice transcript\n\n{_FALLBACK_MARKER}\n{_FALLBACK_PROMPT}"
    assert omitted_inner.requests[0].messages[0].content == expected
    assert omitted_inner.requests[1].messages[0].content == expected

    gap = InvalidRequest("No endpoints found that support input audio", provider="Scripted", status_code=404)
    learned_inner = _ScriptedProvider(
        [[gap], [_turn()], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://learn-audio/v1"),
    )
    learned = _fallback_stage(learned_inner)
    await drain(learned, ModelRequest(messages=[voice]))
    await drain(learned, follow_up)
    assert learned_inner.requests[1].messages[0].content == expected
    assert learned_inner.requests[2].messages[0].content == expected


@pytest.mark.asyncio
async def test_answered_audio_never_causes_a_spurious_retry_or_resends_on_later_media_rejection() -> None:
    voice = _user("Voice transcript", audio=[_CLIP])
    asst = _tool_call_assistant("call_1")
    tool = Message(role="tool", tool_call_id="call_1", content="ok")

    no_media_left = _ScriptedProvider([[_rejection(message="Bad tool schema")], [_turn()]])
    with pytest.raises(InvalidRequest):
        await drain(_fallback_stage(no_media_left), ModelRequest(messages=[voice, asst, tool]))
    assert len(no_media_left.requests) == 1

    later_bad_image = _ScriptedProvider([[_rejection("att_bad")], [_turn()]])
    await drain(
        _fallback_stage(later_bad_image),
        ModelRequest(messages=[voice, asst, tool, _user("Look", images=[_image("att_bad")])]),
    )
    retried_voice, _, _, retried_look = later_bad_image.requests[1].messages
    assert retried_voice.audio is None
    assert _ANSWERED_AUDIO_MARKER in str(retried_voice.content)
    assert _FALLBACK_MARKER not in str(retried_voice.content)
    assert retried_look.images is None
    assert _FALLBACK_MARKER in str(retried_look.content)


def _first_image(message: Message) -> Image:
    assert message.images
    return message.images[0]


def _webp_bytes(
    *,
    rgba: bool = False,
    animated: bool = False,
    size: tuple[int, int] = (12, 10),
    noisy: bool = False,
) -> bytes:
    from PIL import Image as PILImage  # noqa: PLC0415

    buf = io.BytesIO()
    if animated:
        frame0 = PILImage.new("RGB", size, (220, 20, 20))
        frame1 = PILImage.new("RGB", size, (20, 20, 220))
        frame0.save(buf, format="WEBP", save_all=True, append_images=[frame1], duration=50, loop=0)
    elif noisy:
        mode = "RGBA" if rgba else "RGB"
        channels = 4 if rgba else 3
        width, height = size
        noise = hashlib.shake_128(b"webp-test").digest(width * height * channels)
        pixels = bytes(
            (x * 2 + (noise[(y * width + x) * channels + ch] & 15)) & 0xFF
            for y in range(height)
            for x in range(width)
            for ch in range(channels)
        )
        PILImage.frombytes(mode, size, pixels).save(buf, format="WEBP", lossless=True)
    elif rgba:
        PILImage.new("RGBA", size, (20, 40, 220, 128)).save(buf, format="WEBP")
    else:
        PILImage.new("RGB", size, (220, 40, 20)).save(buf, format="WEBP")
    return buf.getvalue()


def test_webp_transcode_handles_opaque_rgba_filepath_animated_resize_bounds_and_remote(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from PIL import Image as PILImage  # noqa: PLC0415

    path = tmp_path / "photo.webp"
    path.write_bytes(_webp_bytes())
    opaque = Image(id="att_opaque", content=_webp_bytes(), mime_type="image/webp", format="webp")
    rgba = Image(id="att_rgba", content=_webp_bytes(rgba=True), mime_type="image/webp")
    from_disk = Image(
        id="att_disk",
        filepath=str(path),
        detail="high",
        alt_text="caption",
        metadata={"k": "v"},
    )
    animated = Image(id="att_anim", content=_webp_bytes(animated=True), mime_type="image/webp")
    oversized = Image(id="att_big", content=_webp_bytes(size=(2400, 1600)), mime_type="image/webp")
    remote = Image(id="att_url", url="https://media.test/pic.webp")
    original = _user("Look", images=[opaque, rgba, from_disk, animated, oversized, remote])

    rewritten = webp_stage._transcode_webp_messages([original])
    assert rewritten is not None
    assert original.images == [opaque, rgba, from_disk, animated, oversized, remote]
    out_opaque, out_rgba, out_disk, out_anim, out_big, out_remote = rewritten[0].images or ()
    for item in (out_opaque, out_rgba, out_disk, out_anim, out_big):
        assert (item.filepath, item.url, item.format, item.mime_type) == (None, None, None, "image/png")
        assert item.content is not None
        assert image_format(item.content) == "png"
    assert (out_disk.id, out_disk.detail, out_disk.alt_text, out_disk.metadata) == (
        "att_disk",
        "high",
        "caption",
        {"k": "v"},
    )
    assert out_remote is remote
    with PILImage.open(io.BytesIO(out_rgba.content or b"")) as decoded_rgba:
        assert "A" in decoded_rgba.getbands()
    with PILImage.open(io.BytesIO(out_anim.content or b"")) as decoded_anim:
        pixel = cast("tuple[int, int, int]", decoded_anim.convert("RGB").getpixel((0, 0)))
        assert pixel[0] > 180
        assert pixel[2] < 80
    with PILImage.open(io.BytesIO(out_big.content or b"")) as decoded_big:
        assert max(decoded_big.size) <= 2048

    noisy_opaque = Image(id="att_noisy", content=_webp_bytes(size=(128, 128), noisy=True), mime_type="image/webp")
    noisy_rgba = Image(
        id="att_noisy_rgba",
        content=_webp_bytes(rgba=True, size=(128, 128), noisy=True),
        mime_type="image/webp",
    )
    monkeypatch.setattr(webp_stage, "_MAX_WEBP_OUTPUT_BYTES", 10_000)
    bounded = webp_stage._transcode_webp_messages([_user("Bounded", images=[noisy_opaque, noisy_rgba])])
    assert bounded is not None
    bounded_opaque, bounded_rgba = bounded[0].images or ()
    assert (bounded_opaque.mime_type, image_format(bounded_opaque.content or b"")) == ("image/jpeg", "jpeg")
    assert bounded_rgba is noisy_rgba


@pytest.mark.asyncio
async def test_webp_format_rejection_transcodes_learns_per_route_and_updates_context_key() -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp", format="webp")
    rejection = classify_provider_error(
        "Only JPEG and PNG images are supported",
        provider="Scripted",
        status_code=400,
        code="invalid_image_format",
    )
    first = _ScriptedProvider(
        [[rejection], [_turn()], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://webp-one/v1"),
    )
    first_provider = WrappedProvider(
        first,
        partial(media_fallback_stream, fallback_prompt=_FALLBACK_PROMPT),
        media_fallback_projection(_FALLBACK_PROMPT),
    )
    other = _ScriptedProvider([[_turn()]], identity=replace(_IDENTITY, endpoint="http://webp-two/v1"))
    request = ModelRequest(messages=[_user(_PROMPT, images=[webp])])
    key_before = first_provider.context_key(request)

    await drain(first_provider, request)
    assert first_provider.context_key(request) != key_before
    await drain(first_provider, request)
    await drain(_fallback_stage(other), request)

    assert len(first.requests) == 3
    assert image_format(_first_image(first.requests[0].messages[0]).content or b"") == "webp"
    for sent_request in (first.requests[1], first.requests[2]):
        sent_img = _first_image(sent_request.messages[0])
        assert (sent_img.mime_type, sent_img.format) == ("image/png", None)
        assert image_format(sent_img.content or b"") == "png"
    assert image_format(_first_image(other.requests[0].messages[0]).content or b"") == "webp"


@pytest.mark.asyncio
async def test_reversed_webp_combination_does_not_teach_the_route() -> None:
    image = Image(content=_webp_bytes(), mime_type="image/webp")
    inner = _ScriptedProvider([[_rejection(message="Video input is not supported with WebP")], [_turn()], [_turn()]])
    mixed = ModelRequest(messages=[_user(images=[image], videos=[Video(content=b"video")])])
    image_only = ModelRequest(messages=[_user(images=[image])])
    provider = _fallback_stage(inner)

    await drain(provider, mixed)
    await drain(provider, image_only)

    assert image_format(_first_image(inner.requests[1].messages[0]).content or b"") == "png"
    assert inner.requests[1].messages[0].videos == mixed.messages[0].videos
    assert inner.requests[2].messages == image_only.messages


@pytest.mark.asyncio
async def test_a_webp_removed_by_id_is_not_transcoded_for_the_image_still_sent() -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp")
    unreadable = _rejection(webp.id, message="The image attachment could not be read")
    webp_error = classify_provider_error("Unsupported MIME type: image/webp", provider="Scripted", status_code=400)
    inner = _ScriptedProvider([[unreadable], [webp_error], [_turn()]])
    request = ModelRequest(messages=[_user(_PROMPT, images=[webp, _image()])])

    await drain(_fallback_stage(inner), request)

    # Transcoding only the removed WebP would resend the second attempt unchanged.
    assert [attempt.messages[0].images for attempt in inner.requests] == [[webp, _image()], [_image()], None]


@pytest.mark.asyncio
async def test_webp_transcode_is_preserved_across_subsequent_file_rejection() -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp")
    webp_error = classify_provider_error("Unsupported MIME type: image/webp", provider="Scripted", status_code=400)
    pdf_error = _rejection(_REPORT.id, message="Unsupported file type")
    inner = _ScriptedProvider(
        [[webp_error], [pdf_error], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://webp-and-pdf/v1"),
    )
    request = ModelRequest(messages=[_user(_PROMPT, images=[webp], files=[_REPORT])])

    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    final_msg = inner.requests[2].messages[0]
    assert final_msg.files is None
    assert image_format(_first_image(final_msg).content or b"") == "png"
    assert webp_stage.media_route(inner) in webp_stage.LEARNED_WEBP_UNSUPPORTED


@pytest.mark.asyncio
async def test_post_transcode_413_drops_only_images_and_preserves_pdf() -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp")
    webp_error = classify_provider_error("Unsupported MIME type: image/webp", provider="Scripted", status_code=400)
    too_large = classify_provider_error("Payload too large", provider="Scripted", status_code=413)
    inner = _ScriptedProvider(
        [[webp_error], [too_large], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://webp-413/v1"),
    )
    request = ModelRequest(messages=[_user(_PROMPT, images=[webp], files=[_REPORT])])

    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    assert image_format(_first_image(inner.requests[1].messages[0]).content or b"") == "png"
    final_msg = inner.requests[2].messages[0]
    assert (final_msg.images, final_msg.files) == (None, [_REPORT])
    assert webp_stage.media_route(inner) not in webp_stage.LEARNED_WEBP_UNSUPPORTED


@pytest.mark.asyncio
async def test_oversized_transparent_webp_skips_transcode_and_preserves_pdf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rgba = Image(id="att_rgba", content=_webp_bytes(rgba=True), mime_type="image/webp")
    rejection = classify_provider_error(
        "Unsupported MIME type: image/webp",
        provider="Scripted",
        status_code=400,
    )
    rejection.rejected_media = frozenset({rgba.id})
    inner = _ScriptedProvider(
        [[rejection], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://oversized-rgba/v1"),
    )
    monkeypatch.setattr(webp_stage, "_MAX_WEBP_OUTPUT_BYTES", 20)

    await drain(_fallback_stage(inner), ModelRequest(messages=[_user(_PROMPT, images=[rgba], files=[_REPORT])]))

    assert len(inner.requests) == 2
    retried = inner.requests[1].messages[0]
    assert (retried.images, retried.files) == (None, [_REPORT])
    assert webp_stage.media_route(inner) not in webp_stage.LEARNED_WEBP_UNSUPPORTED


@pytest.mark.asyncio
async def test_webp_text_only_model_skips_transcode_and_learns_image_unsupported() -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp")
    gap = classify_provider_error("This model does not support image input", provider="Scripted", status_code=400)
    inner = _ScriptedProvider(
        [[gap], [_turn()], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://text-only/v1"),
    )
    request = ModelRequest(messages=[_user(_PROMPT, images=[webp])])

    await drain(_fallback_stage(inner), request)
    await drain(_fallback_stage(inner), request)

    assert len(inner.requests) == 3
    assert inner.requests[1].messages[0].images is None
    assert inner.requests[2].messages[0].images is None
    assert webp_stage.media_route(inner) not in webp_stage.LEARNED_WEBP_UNSUPPORTED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second_error",
    [
        classify_provider_error("Invalid image", provider="Scripted", status_code=400),
        classify_provider_error("This model does not support images", provider="Scripted", status_code=400),
    ],
    ids=["invalid-image", "capability-gap"],
)
async def test_webp_still_rejected_after_transcode_strips_images_without_learning_webp(
    second_error: ProviderError,
) -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp")
    first_error = classify_provider_error(
        "Invalid image format",
        provider="Scripted",
        status_code=400,
        code="invalid_image_format",
    )
    inner = _ScriptedProvider(
        [[first_error], [second_error], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://still-rejects/v1"),
    )

    await drain(_fallback_stage(inner), ModelRequest(messages=[_user(_PROMPT, images=[webp])]))

    assert len(inner.requests) == 3
    assert image_format(_first_image(inner.requests[1].messages[0]).content or b"") == "png"
    assert inner.requests[2].messages[0].images is None
    assert webp_stage.media_route(inner) not in webp_stage.LEARNED_WEBP_UNSUPPORTED


@pytest.mark.asyncio
async def test_corrupt_webp_falls_back_to_stripping_without_crashing_or_learning_webp() -> None:
    corrupt = Image(id="att_corrupt", content=b"RIFF\x00\x00\x00\x00WEBPcorrupt", mime_type="image/webp")
    rejection = classify_provider_error(
        "Invalid image format",
        provider="Scripted",
        status_code=400,
        code="invalid_image_format",
    )
    inner = _ScriptedProvider(
        [[rejection], [_turn()]],
        identity=replace(_IDENTITY, endpoint="http://corrupt-webp/v1"),
    )

    await drain(_fallback_stage(inner), ModelRequest(messages=[_user(_PROMPT, images=[corrupt])]))

    assert len(inner.requests) == 2
    assert inner.requests[1].messages[0].images is None
    assert webp_stage.media_route(inner) not in webp_stage.LEARNED_WEBP_UNSUPPORTED


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["failed", "cancelled"])
async def test_unfinished_transcoded_webp_retry_never_learns_route(end: str) -> None:
    webp = Image(id="att_webp", content=_webp_bytes(), mime_type="image/webp")
    rejection = classify_provider_error("Unsupported MIME type: image/webp", provider="Scripted", status_code=400)
    waiting = asyncio.Event()

    async def wait_for_cancellation() -> None:
        waiting.set()
        await asyncio.Event().wait()

    second_attempt: list[_Step] = (
        [TextDelta("partial"), ProviderError("boom", provider="Scripted")]
        if end == "failed"
        else [Await(wait_for_cancellation)]
    )
    inner = _ScriptedProvider(
        [[rejection], second_attempt, [_turn()]],
        identity=replace(_IDENTITY, endpoint=f"http://unfinished-{end}/v1"),
    )
    provider = _fallback_stage(inner)
    request = ModelRequest(messages=[_user(_PROMPT, images=[webp])])

    if end == "cancelled":
        task = asyncio.create_task(drain(provider, request))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(ProviderError):
            await drain(provider, request)

    assert webp_stage.media_route(inner) not in webp_stage.LEARNED_WEBP_UNSUPPORTED
    await drain(provider, request)
    assert image_format(_first_image(inner.requests[-1].messages[0]).content or b"") == "webp"


def test_importing_media_pipeline_does_not_import_pillow() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import mindroom.llm.image_encoding, mindroom.providers.pipeline.media, mindroom.providers.pipeline.webp; assert 'PIL' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0


# --- Portable tool search -------------------------------------------------------------------------------------


def _tool(name: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=name,
        parameters={"type": "object"},
        strict=None,
    )


@pytest.mark.asyncio
async def test_portable_tool_search_hides_deferred_tools_behind_call_tool() -> None:
    stored_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "lookup_order", "arguments": '{"order_id": "A-1"}'},
    }
    messages = [
        Message(role="assistant", tool_calls=[stored_call]),
        Message(role="tool", tool_call_id="call_1", tool_name="lookup_order", content="shipped"),
    ]
    inner = _ScriptedProvider([[_turn()]])
    request = ModelRequest(
        messages=messages,
        tools=[_tool("call_tool"), _tool("lookup_order"), _tool("tool_search")],
        deferred_tools=DeferredTools(names=frozenset({"lookup_order"}), portable=True),
    )

    await drain(WrappedProvider(inner, portable_tool_search_stream), request)

    sent = inner.requests[0]
    assert [tool.name for tool in sent.tools] == ["call_tool", "tool_search"]
    assert sent.deferred_tools == DeferredTools()
    assert sent.messages[0].tool_calls == [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "call_tool",
                "arguments": '{"name": "lookup_order", "arguments": {"order_id": "A-1"}}',
            },
        },
    ]
    assert sent.messages[1].tool_name == "call_tool"
    assert messages[0].tool_calls == [stored_call]


@pytest.mark.asyncio
async def test_native_tool_search_routes_receive_the_deferred_names() -> None:
    inner = _ScriptedProvider([[_turn()]], capabilities=Capabilities(native_tool_search=True))
    request = ModelRequest(
        messages=[_user()],
        tools=[_tool("lookup_order")],
        deferred_tools=DeferredTools(names=frozenset({"lookup_order"})),
    )

    await drain(WrappedProvider(inner, portable_tool_search_stream), request)

    assert inner.requests[0] is request


def _stored_call(call_id: str, name: str, arguments: str) -> dict[str, object]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.mark.asyncio
async def test_portable_tool_search_projects_stored_calls_byte_stably() -> None:
    """Repeated requests wrap the same deferred call identically and leave eager and unknown calls untouched."""
    eager = _stored_call("call_2", "shell", "{}")
    legacy = _stored_call("call_3", "load_tool", '{"tool_name": "crm"}')
    assistant = Message(role="assistant", tool_calls=[_stored_call("call_1", "lookup_order", '{"note": "é"}'), eager])
    untouched = Message(role="assistant", tool_calls=[legacy])
    inner = _ScriptedProvider([[_turn()], [_turn()]])
    request = ModelRequest(
        messages=[assistant, untouched],
        deferred_tools=DeferredTools(names=frozenset({"lookup_order"}), portable=True),
    )

    await drain(WrappedProvider(inner, portable_tool_search_stream), request)
    await drain(WrappedProvider(inner, portable_tool_search_stream), request)

    first, second = (sent.messages for sent in inner.requests)
    assert first[0].tool_calls == second[0].tool_calls
    assert first[0].tool_calls[0]["function"]["arguments"] == '{"name": "lookup_order", "arguments": {"note": "é"}}'
    assert first[0].tool_calls[1] is eager
    assert first[1] is untouched


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "arguments"),
    [
        ("{'order_id': 'A-1'}", {"order_id": "A-1"}),
        ("[]", {}),
        ("", {}),
        ('"A-1"', {}),
        ('{{"id": 1}}', {}),
    ],
    ids=["python-literal", "empty-list", "empty", "not-an-object", "unparseable"],
)
async def test_portable_tool_search_wraps_stored_arguments_as_an_object(stored: str, arguments: dict[str, str]) -> None:
    """Stored arguments Agno accepted keep their values; malformed ones wrap as empty instead of breaking the thread."""
    assistant = Message(role="assistant", tool_calls=[_stored_call("call_1", "lookup_order", stored)])
    inner = _ScriptedProvider([[_turn()]])
    request = ModelRequest(
        messages=[assistant],
        deferred_tools=DeferredTools(names=frozenset({"lookup_order"}), portable=True),
    )

    await drain(WrappedProvider(inner, portable_tool_search_stream), request)

    wrapped = inner.requests[0].messages[0].tool_calls[0]["function"]["arguments"]
    assert json.loads(wrapped) == {"name": "lookup_order", "arguments": arguments}


# --- Safeguard refusal ----------------------------------------------------------------------------------------


def _refusal(usage: MessageMetrics, stop_reason: StopReason = "refusal") -> TurnCompleted:
    return TurnCompleted(message=Message(role="assistant", metrics=usage), stop_reason=stop_reason)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["refusal", "content_filter"])
async def test_a_refused_turn_raises_the_typed_refusal_after_its_usage(stop_reason: StopReason) -> None:
    """A safety filter's stop is a refusal too: OpenRouter reports Claude's refusals as ``content_filter``."""
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=40, output_tokens=9, total_tokens=49))
    inner = _ScriptedProvider([[UsageReported(usage), _refusal(usage, stop_reason)]])
    events = WrappedProvider(inner, refusal_stream).stream(ModelRequest(messages=[_user()]))

    assert await anext(events) == UsageReported(usage)
    with pytest.raises(ModelSafeguardRefusal) as raised:
        await anext(events)

    refusal = raised.value
    assert (str(refusal), refusal.code, refusal.provider, refusal.retryable) == (
        _MODEL_SAFEGUARD_REFUSAL_MESSAGE,
        SAFEGUARD_REFUSAL,
        "Scripted",
        False,
    )
    assert inner.closed == 1


@pytest.mark.asyncio
async def test_a_refusal_is_neither_retried_nor_resent_without_media() -> None:
    """A transient failure before still retries; the refused attempt ends the request with its media intact."""
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=40, output_tokens=9, total_tokens=49))
    inner = _ScriptedProvider([[_transient()], [UsageReported(usage), _refusal(usage)]])
    provider = pipeline_provider(inner)

    with pytest.raises(ModelSafeguardRefusal):
        await complete(provider, ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    assert len(inner.requests) == 2
    assert all(request.messages[0].images for request in inner.requests)


# --- An account out of credit ---------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_account_out_of_credit_is_neither_retried_nor_resent_without_media() -> None:
    """Only a change to the account's billing lets the request through, and its media did not cause the failure."""
    quota = classify_provider_error(
        "You exceeded your current quota, please check your plan and billing details.",
        provider="Scripted",
        status_code=429,
        code="insufficient_quota",
    )
    inner = _ScriptedProvider([[quota], [_turn()]])

    with pytest.raises(ProviderError) as raised:
        await complete(pipeline_provider(inner), ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    assert raised.value.code == QUOTA_EXHAUSTED
    assert len(inner.requests) == 1


# --- Malformed tool-call guidance -----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_malformed_tool_call_is_retried_with_guidance_on_the_retried_request_only() -> None:
    """The guidance is appended to the resent request, never to the caller's conversation; usage carries over."""
    failed = MessageMetrics(tokens=TokenCounts(input_tokens=30, total_tokens=30))
    final = MessageMetrics(tokens=TokenCounts(input_tokens=42, output_tokens=12, total_tokens=54))
    inner = _ScriptedProvider(
        [[UsageReported(failed), _malformed()], [TextDelta("done"), UsageReported(final), _turn(usage=final)]],
    )
    message = _user()
    conversation = [message]
    request = ModelRequest(messages=conversation)

    events = await drain(WrappedProvider(inner, guidance_retry_stream), request)

    first, retried = inner.requests
    *resent, guidance = retried.messages
    assert first is request
    assert resent == [message]
    assert (guidance.role, guidance.content) == ("user", _MALFORMED_FUNCTION_CALL_GUIDANCE)
    assert conversation == [message]
    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.metrics.to_dict() == {"input_tokens": 72, "output_tokens": 12, "total_tokens": 84}
    assert finished.message.meta.aggregate_usage is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "attempt",
    [[TextDelta("partial"), _malformed()], [InvalidRequest("bad", provider="Scripted", status_code=400)]],
    ids=["malformed-after-output", "other-error"],
)
async def test_only_a_malformed_tool_call_before_output_gets_guidance(attempt: list[_Step]) -> None:
    inner = _ScriptedProvider([attempt, [_turn()]])

    with pytest.raises(ProviderError):
        await drain(WrappedProvider(inner, guidance_retry_stream), ModelRequest(messages=[_user()]))

    assert len(inner.requests) == 1


# --- Request logging ------------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("broken_sink", [False, True], ids=["no-sink", "broken-sink"])
async def test_request_log_records_the_request_and_its_usage(tmp_path: Path, *, broken_sink: bool) -> None:
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=42, output_tokens=12, total_tokens=54, cache_read_tokens=30))
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]], model_params={"temperature": 0.2})
    log = RequestLog(
        model_name="default",
        configured_provider="openai",
        debug=DebugConfig(log_llm_requests=True, llm_request_log_dir=str(tmp_path)),
        storage_root=tmp_path / "unused",
    )
    request = ModelRequest(messages=[Message(role="system", content="Be brief."), _user()], tools=[_tool("search")])

    def fail(_call: ProviderCall) -> None:
        msg = "sink rejected the call"
        raise RuntimeError(msg)

    if broken_sink:
        request = replace(request, provider_call_sink=ProviderCallSink(record=fail))
    with capture_logs() as logs:
        await drain(WrappedProvider(inner, partial(logged_stream, log=log)), request)
    assert any(entry["event"] == "LLM usage" and entry["usage_available"] for entry in logs)
    assert any(entry["event"] == "Failed to record provider call" for entry in logs) is broken_sink

    (log_file,) = tmp_path.glob("llm-requests-*.jsonl")
    request_record, response_record = (json.loads(line) for line in log_file.read_text().splitlines())
    assert request_record["body"] == scripted_body(_IDENTITY, request)
    assert request_record["model_params"] == {"temperature": 0.2}
    assert response_record["request_log_id"] == request_record["request_log_id"]
    assert response_record["usage"] == {
        "input_tokens": 42,
        "output_tokens": 12,
        "cache_read_tokens": 30,
        "cache_write_tokens": 0,
    }


@pytest.mark.asyncio
async def test_the_request_record_is_written_before_the_request_is_sent(tmp_path: Path) -> None:
    """The adapter sends only once its record is on disk, so a request that hangs or crashes is still logged."""
    seen_before_reply: list[dict[str, object]] = []

    async def read_log() -> None:
        seen_before_reply.extend(_log_records(tmp_path))

    inner = _ScriptedProvider([[Await(read_log), _turn()]])

    await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), _request())

    assert seen_before_reply == _log_records(tmp_path)
    assert [record["body"] for record in seen_before_reply] == [scripted_body(_IDENTITY, _request())]


@pytest.mark.asyncio
async def test_a_request_that_is_never_sent_logs_only_its_usage_line(tmp_path: Path) -> None:
    """An attempt that fails before its adapter sends a body, such as one with an unreadable file, writes no record."""
    unsent = _ScriptedProvider([[InvalidRequest("unreadable file", provider="Scripted")]], sends=False)

    with capture_logs() as logs, pytest.raises(InvalidRequest, match="unreadable file"):
        await drain(WrappedProvider(unsent, partial(logged_stream, log=_request_log(tmp_path))), _request())

    assert not list(tmp_path.glob("llm-requests-*.jsonl"))
    assert [entry["usage_available"] for entry in logs if entry["event"] == "LLM usage"] == [False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deferred", "expected"),
    [(frozenset({"lookup_order", "archive_order"}), ["archive_order", "lookup_order"]), (frozenset(), [])],
    ids=["deferred", "none"],
)
async def test_request_log_names_the_deferred_tools(
    tmp_path: Path,
    deferred: frozenset[str],
    expected: list[str],
) -> None:
    """The record lists the deferred tool names, sorted, beside the body the route sent."""
    inner = _ScriptedProvider([[_turn()]])
    request = ModelRequest(
        messages=[_user()],
        tools=[_tool("search"), _tool("lookup_order"), _tool("archive_order")],
        deferred_tools=DeferredTools(names=deferred),
    )

    await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), request)

    [record] = _log_records(tmp_path)
    assert record["deferred_tool_names"] == expected


@pytest.mark.asyncio
async def test_request_log_builds_the_record_off_the_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Serializing a long conversation must not stall the loop, so the record is built in the thread that writes it."""
    inner = _ScriptedProvider([[_turn()]])
    build_threads: list[int] = []
    write_record = request_log_stage._write_request_record

    def record_build_thread(*args: object, **kwargs: object) -> None:
        build_threads.append(threading.get_ident())
        write_record(*args, **kwargs)

    monkeypatch.setattr(request_log_stage, "_write_request_record", record_build_thread)
    request = ModelRequest(messages=[_user("hi")], tools=[_tool("search")])

    await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), request)

    [record] = _log_records(tmp_path)
    assert record["body"] == scripted_body(_IDENTITY, request)
    assert len(build_threads) == 1
    assert build_threads[0] != threading.get_ident()


def _request_log(tmp_path: Path, *, enabled: bool = True, provider: str = "openai") -> RequestLog:
    return RequestLog(
        model_name="default",
        configured_provider=provider,
        debug=DebugConfig(log_llm_requests=enabled, llm_request_log_dir=str(tmp_path) if enabled else None),
        storage_root=tmp_path / "default",
    )


def _log_records(tmp_path: Path) -> list[dict[str, object]]:
    (log_file,) = tmp_path.glob("llm-requests-*.jsonl")
    return [json.loads(line) for line in log_file.read_text().splitlines()]


@pytest.mark.asyncio
async def test_request_log_masks_credentials_before_writing(tmp_path: Path) -> None:
    inner = _ScriptedProvider([[_turn()]])
    leaked = "call failed with Authorization: Bearer auth-secret and api_key=api-secret"
    request = ModelRequest(messages=[_user(leaked)])

    with bind_llm_request_log_context(callback_url="https://example.test/cb?code=code-secret&keep=1"):
        await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), request)

    [record] = _log_records(tmp_path)
    assert record["body"]["messages"][0]["content"] == (
        "call failed with Authorization: Bearer ***redacted*** and api_key=***redacted***"
    )
    assert record["callback_url"] == "https://example.test/cb?code=***redacted***&keep=1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("context", "agent"),
    [({}, None), ({"agent_id": "code", "session_id": "session-1"}, "code")],
    ids=["no-agent", "agent"],
)
async def test_request_log_names_the_model_config_and_takes_the_agent_from_the_context(
    tmp_path: Path,
    context: dict[str, str],
    agent: str | None,
) -> None:
    """Both records name the model config as ``model_name``; only a context that binds an agent gives ``agent_id``."""
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, output_tokens=1))
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]])

    with bind_llm_request_log_context(**context):
        await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), _request())

    records = _log_records(tmp_path)
    assert [(record.get("record"), record.get("model_name"), record.get("agent_id")) for record in records] == [
        (None, "default", agent),
        ("response", "default", agent),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "context_tokens", "uncached", "ratio"),
    [("OpenAI", 1_000, 200, 0.8), ("Anthropic", 1_900, 1_100, 0.421053)],
    ids=["cache-inside-input", "cache-beside-input"],
)
@pytest.mark.parametrize("from_callback", [False, True], ids=["settings", "callback"])
async def test_usage_telemetry_is_logged_without_the_request_log(
    tmp_path: Path,
    provider: str,
    context_tokens: int,
    uncached: int,
    ratio: float,
    *,
    from_callback: bool,
) -> None:
    """Every request reports its usage; Anthropic counts cached tokens beside the input, not inside it."""
    usage = MessageMetrics(
        tokens=TokenCounts(
            input_tokens=1_000,
            output_tokens=50,
            reasoning_tokens=20,
            cache_read_tokens=800,
            cache_write_tokens=100,
        ),
    )
    identity = replace(_IDENTITY, provider=provider)
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]], identity=identity)
    log = _request_log(tmp_path, enabled=False, provider=provider.lower())
    if from_callback:
        log = replace(log, debug=lambda: DebugConfig(log_llm_requests=False))

    with capture_logs() as logs, bind_llm_request_log_context(correlation_id="corr-1", full_prompt="private"):
        await drain(WrappedProvider(inner, partial(logged_stream, log=log)), ModelRequest(messages=[_user()]))

    assert list(tmp_path.iterdir()) == []
    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert len(usage_log.pop("provider_attempt_id")) == 32
    assert [usage_log] == [
        {
            "event": "LLM usage",
            "log_level": "info",
            "model_name": "default",
            "model_id": "scripted",
            "provider": provider,
            "usage_available": True,
            "stop_reason": "end",
            "correlation_id": "corr-1",
            "input_tokens": 1_000,
            "context_input_tokens": context_tokens,
            "output_tokens": 50,
            "reasoning_tokens": 20,
            "cache_read_tokens": 800,
            "cache_write_tokens": 100,
            "uncached_input_tokens": uncached,
            "cache_read_ratio": ratio,
        },
    ]


@pytest.mark.asyncio
async def test_usage_telemetry_logs_a_compacted_claude_request_s_final_iteration_context(tmp_path: Path) -> None:
    """After a native compaction the context fields read the final iteration, while the billed counters sum them all."""
    usage = MessageMetrics(
        tokens=TokenCounts(input_tokens=30_000, output_tokens=900, cache_read_tokens=5_000),
        context=TokenCounts(input_tokens=1_200, cache_read_tokens=300, cache_write_tokens=100),
    )
    identity = replace(_IDENTITY, provider="Anthropic")
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]], identity=identity)
    log = _request_log(tmp_path, enabled=False, provider="anthropic")

    with capture_logs() as logs:
        await drain(WrappedProvider(inner, partial(logged_stream, log=log)), ModelRequest(messages=[_user()]))

    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    fields = ("input_tokens", "cache_read_tokens", "context_input_tokens", "uncached_input_tokens", "cache_read_ratio")
    assert {field: usage_log[field] for field in fields} == {
        "input_tokens": 30_000,
        "cache_read_tokens": 5_000,
        "context_input_tokens": 1_600,
        "uncached_input_tokens": 1_300,
        "cache_read_ratio": 0.1875,
    }


@pytest.mark.asyncio
async def test_usage_telemetry_logs_no_context_for_a_request_that_reported_no_input(tmp_path: Path) -> None:
    """A request whose usage counted no input logs its billed counters and no context size."""
    usage = MessageMetrics(tokens=TokenCounts(output_tokens=7))
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]])
    log = _request_log(tmp_path, enabled=False)

    with capture_logs() as logs:
        await drain(WrappedProvider(inner, partial(logged_stream, log=log)), _request())

    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    fields = ("output_tokens", "context_input_tokens", "uncached_input_tokens", "cache_read_ratio")
    assert {field: usage_log[field] for field in fields} == {
        "output_tokens": 7,
        "context_input_tokens": None,
        "uncached_input_tokens": None,
        "cache_read_ratio": 0.0,
    }


@pytest.mark.asyncio
async def test_usage_telemetry_bounds_over_reported_cache_reads_to_the_context(tmp_path: Path) -> None:
    """An OpenAI-compatible server can report more cached tokens than prompt tokens; the log splits as the meter does."""
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=100, output_tokens=5, cache_read_tokens=150))
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]])
    log = _request_log(tmp_path, enabled=False)

    with capture_logs() as logs:
        await drain(WrappedProvider(inner, partial(logged_stream, log=log)), _request())

    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    fields = ("cache_read_tokens", "context_input_tokens", "uncached_input_tokens", "cache_read_ratio")
    assert {field: usage_log[field] for field in fields} == {
        "cache_read_tokens": 150,
        "context_input_tokens": 100,
        "uncached_input_tokens": 0,
        "cache_read_ratio": 1.0,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("zero_report", [False, True], ids=["no-report", "all-zero-report"])
async def test_a_request_without_usage_is_reported_and_writes_no_response_record(
    tmp_path: Path,
    zero_report: bool,
) -> None:
    """A report whose counters are all zero, as some OpenAI-compatible servers send, is no usage either."""
    served = Message(role="assistant", content="ok", provider_data={"model_extra": {"provider": "OpenInference"}})
    reports = [UsageReported(MessageMetrics(duration=0.2), final=False)] if zero_report else []
    inner = _ScriptedProvider([[*reports, TurnCompleted(message=served, stop_reason="end")]])

    with capture_logs() as logs:
        await drain(
            WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))),
            ModelRequest(messages=[_user()]),
        )

    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert (usage_log["usage_available"], usage_log["served_provider"]) == (False, "OpenInference")
    assert "input_tokens" not in usage_log
    assert [record.get("record") for record in _log_records(tmp_path)] == [None]


@pytest.mark.asyncio
async def test_a_failing_request_log_neither_fails_the_request_nor_hides_its_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unwritable(_path: Path, _payload: dict[str, object]) -> None:
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(request_log_stage, "_write_line", unwritable)
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, output_tokens=1))
    answered = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]])
    failed = _ScriptedProvider([[InvalidRequest("bad request", provider="Scripted", status_code=400)]])

    with capture_logs() as logs:
        events = await drain(WrappedProvider(answered, partial(logged_stream, log=_request_log(tmp_path))), _request())
        with pytest.raises(InvalidRequest, match="bad request"):
            await drain(WrappedProvider(failed, partial(logged_stream, log=_request_log(tmp_path))), _request())

    assert isinstance(events[-1], TurnCompleted)
    assert [entry["usage_available"] for entry in logs if entry["event"] == "LLM usage"] == [True, False]
    assert [
        (entry.get("model_name"), entry.get("agent_name"))
        for entry in logs
        if entry["event"] == "Failed to persist LLM request log"
    ] == [("default", None)] * 2
    # A response record joins only a logged request, so none is attempted after its request record failed.
    assert not [entry for entry in logs if entry["event"] == "Failed to emit LLM response telemetry"]


@pytest.mark.asyncio
async def test_a_response_record_that_cannot_be_written_is_reported_and_the_answer_still_arrives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disk that fills between the request and response records costs only the response record."""
    write_line = request_log_stage._write_line
    written: list[dict[str, object]] = []

    def fills_after_one_line(path: Path, payload: dict[str, object]) -> None:
        if written:
            message = "No space left on device"
            raise OSError(message)
        written.append(payload)
        write_line(path, payload)

    monkeypatch.setattr(request_log_stage, "_write_line", fills_after_one_line)
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, output_tokens=1))
    inner = _ScriptedProvider([[UsageReported(usage), _turn(usage=usage)]])

    with capture_logs() as logs:
        events = await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), _request())

    assert isinstance(events[-1], TurnCompleted)
    assert [record.get("record") for record in _log_records(tmp_path)] == [None]
    assert [entry["event"] for entry in logs if entry["log_level"] in {"info", "error"}] == [
        "LLM usage",
        "Failed to emit LLM response telemetry",
    ]
    [failure] = [entry for entry in logs if entry["event"] == "Failed to emit LLM response telemetry"]
    assert (failure.get("model_name"), failure.get("agent_name")) == ("default", None)


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["sink", "request", "response"])
@pytest.mark.parametrize("mode", ["allowed", "team", "broken-policy", "broken-logger"])
async def test_request_log_failure_diagnostics_preserve_the_provider_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
    mode: str,
) -> None:
    """Team warnings omit tracebacks even when the team can write full requests."""
    event = {
        "sink": "Failed to record provider call",
        "request": "Failed to persist LLM request log",
        "response": "Failed to emit LLM response telemetry",
    }[site]
    diagnostic = RuntimeError("synthetic-telemetry-failure")
    provider_error = InvalidRequest("provider error", provider="Scripted", status_code=400)
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, output_tokens=1))
    answer = _turn(usage=usage)
    inner = _ScriptedProvider([[UsageReported(usage), answer], [UsageReported(usage), provider_error]])
    write_line = request_log_stage._write_line

    def fail_write(path: Path, payload: dict[str, object]) -> None:
        if site == ("response" if payload.get("record") == "response" else "request"):
            raise diagnostic
        write_line(path, payload)

    def fail_sink(_call: ProviderCall) -> None:
        raise diagnostic

    def warning_veto() -> bool:
        if mode == "broken-policy":
            raise diagnostic
        return mode == "team"

    def fail_diagnostic(_logger: object, _method: str, fields: dict[str, Any]) -> dict[str, Any]:
        if mode == "broken-logger" and fields["event"] == event:
            raise diagnostic
        return fields

    monkeypatch.setattr(request_log_stage, "_write_line", fail_write)
    log = replace(_request_log(tmp_path), warning_payload_veto=warning_veto)
    provider = WrappedProvider(inner, partial(logged_stream, log=log))
    sink = ProviderCallSink(record=fail_sink) if site == "sink" else None
    request = replace(_request(), provider_call_sink=sink)
    with capture_logs(processors=[fail_diagnostic]) as logs:
        completed = (await drain(provider, request))[-1]
        assert isinstance(completed, TurnCompleted)
        assert completed.message is answer.message
        with pytest.raises(InvalidRequest) as raised:
            await drain(provider, request)
    assert raised.value is provider_error
    assert [entry["usage_available"] for entry in logs if entry["event"] == "LLM usage"] == [True, True]
    assert len(list(tmp_path.glob("llm-requests-*.jsonl"))) == (0 if site == "request" else 1)

    failures = [entry for entry in logs if entry["event"] == event]
    assert len(failures) == (0 if mode.startswith("broken-") else 2)
    if mode == "allowed":
        assert all(entry["exc_info"] is True and "error_type" not in entry for entry in failures)
    if mode == "team":
        assert all(not entry.get("exc_info") for entry in failures), failures
        assert "synthetic-telemetry-failure" not in repr(failures)
        assert all(not isinstance(value, BaseException) for entry in failures for value in entry.values())
        assert all(entry["error_type"] == "RuntimeError" for entry in failures)


def test_concurrent_large_records_each_land_on_their_own_line(tmp_path: Path) -> None:
    """Records larger than one buffered write, written by concurrent model calls, never share a line."""
    path = tmp_path / "llm-requests.jsonl"
    writers = 8
    records_per_writer = 10
    padding = "x" * (2 * max(io.DEFAULT_BUFFER_SIZE, tmp_path.stat().st_blksize))
    start = threading.Barrier(writers)

    def write(writer: int) -> None:
        start.wait()
        for index in range(records_per_writer):
            request_log_stage._write_line(path, {"writer": writer, "index": index, "padding": padding})

    threads = [threading.Thread(target=write, args=(writer,)) for writer in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert sorted((record["writer"], record["index"]) for record in records) == [
        (writer, index) for writer in range(writers) for index in range(records_per_writer)
    ]


@pytest.mark.asyncio
async def test_usage_seen_before_a_stream_is_abandoned_is_still_recorded(tmp_path: Path) -> None:
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, cache_read_tokens=42))
    inner = _ScriptedProvider([[UsageReported(usage), TextDelta("ok"), TextDelta("never read"), _turn()]])
    stream = WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))).stream(_request())

    assert isinstance(await anext(stream), UsageReported)
    await stream.aclose()

    request_record, response_record = _log_records(tmp_path)
    assert response_record["request_log_id"] == request_record["request_log_id"]
    assert response_record["usage"]["cache_read_tokens"] == 42


@pytest.mark.asyncio
async def test_a_partial_usage_report_of_an_abandoned_stream_is_recorded(tmp_path: Path) -> None:
    """A request cut off after only a partial report logs that usage, as every other consumer settles it."""
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, output_tokens=1, cache_read_tokens=42))
    inner = _ScriptedProvider([[UsageReported(usage, final=False), TextDelta("ok"), TextDelta("never read"), _turn()]])
    stream = WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))).stream(_request())

    with capture_logs() as logs:
        assert isinstance(await anext(stream), UsageReported)
        await stream.aclose()

    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert (usage_log["usage_available"], usage_log["cache_read_tokens"]) == (True, 42)
    _, response_record = _log_records(tmp_path)
    assert response_record["usage"]["cache_read_tokens"] == 42


@pytest.mark.asyncio
async def test_a_failed_attempt_logs_the_partial_usage_it_reported(tmp_path: Path) -> None:
    """An attempt that fails after only a partial report, as a Claude stream can, logs that usage."""
    usage = MessageMetrics(tokens=TokenCounts(input_tokens=3, cache_read_tokens=42))
    inner = _ScriptedProvider([[UsageReported(usage, final=False), _transient()]])

    with capture_logs() as logs, pytest.raises(ProviderUnavailable):
        await drain(WrappedProvider(inner, partial(logged_stream, log=_request_log(tmp_path))), _request())

    [usage_log] = [entry for entry in logs if entry["event"] == "LLM usage"]
    assert (usage_log["usage_available"], usage_log["cache_read_tokens"]) == (True, 42)
    _, response_record = _log_records(tmp_path)
    assert response_record["usage"]["cache_read_tokens"] == 42


def _request() -> ModelRequest:
    return ModelRequest(messages=[_user()])


# --- Stream repetition guard ----------------------------------------------------------------------------------


# Pin the character limit independently of how the stage is implemented.
_GUARD_WINDOW = 16_384


@pytest.mark.asyncio
@pytest.mark.parametrize("period", [1, 37, 201, 1024])
async def test_repetition_is_stopped_at_one_full_window(period: int) -> None:
    pattern = "λ" + "x" * (period - 1)
    output = (pattern * (_GUARD_WINDOW // period + 1))[:_GUARD_WINDOW]
    before = TextDelta(output[:-1])
    inner = _ScriptedProvider([[before, TextDelta(output[-1:]), _turn()]])
    seen: list[StreamEvent] = []

    with capture_logs() as logs, pytest.raises(ProviderUnavailable) as raised:
        await drain_into(seen, WrappedProvider(inner, stream_guard_stream), _request())

    assert seen == [before]
    assert (inner.closed, raised.value.code) == (1, STREAM_DEGENERATE)
    assert logs == [
        {
            "event": "stream_repetition_detected",
            "log_level": "warning",
            "provider": inner.identity.provider,
            "model_id": inner.identity.id,
            "channel": "text",
            "period": period,
            "chars_streamed": _GUARD_WINDOW,
            "window_chars": _GUARD_WINDOW,
        },
    ]


@pytest.mark.parametrize(
    "tail",
    [
        "x" * (_GUARD_WINDOW - 1),
        ("x" * 1024 + "y") * 16,  # Exact period, but off by one above the allowed bound.
        "y" + "x" * (_GUARD_WINDOW - 1),  # The probe matches; the whole window does not.
        *(
            "".join(line.format(i=i) for i in range(1000))
            for line in (
                "def handler_{i}():\n    return jobs[{i}]\n",
                '{{"file":"src/job_{i}.py","line":{i}}}\n',
                "INFO worker completed request {i} in 12 ms\n",
            )
        ),
    ],
    ids=["short", "period-1025", "probe-only", "code", "json", "logs"],
)
def test_exact_period_detector_rejects_near_misses_and_normal_output(tail: str) -> None:
    assert _detect_period(tail[-_GUARD_WINDOW:]) is None


@pytest.mark.asyncio
async def test_guard_rechecks_a_rolling_window_after_the_check_interval() -> None:
    first = ReasoningDelta("prefix" * _GUARD_WINDOW + "!" + "x" * (_GUARD_WINDOW - 1))
    between_checks = ReasoningDelta("x" * 2047)
    inner = _ScriptedProvider([[first, between_checks, ReasoningDelta("x")]])
    seen: list[StreamEvent] = []

    with pytest.raises(ProviderUnavailable, match=f"reasoning: period 1, {len(first.text) + 2048} chars streamed"):
        await drain_into(seen, WrappedProvider(inner, stream_guard_stream), _request())

    assert seen == [first, between_checks]


@pytest.mark.asyncio
async def test_guard_keeps_channels_and_parallel_calls_separate_and_resets_completed_calls() -> None:
    half = "x" * (_GUARD_WINDOW // 2)
    indexed = StreamProgress(produced_work=True, tool_args=half, tool_call_key=0)
    identified = replace(indexed, tool_call_key="call_1")
    unkeyed = replace(indexed, tool_call_key=None)
    ready = ToolCallReady({"id": "call_1", "type": "function", "function": {"name": "demo", "arguments": "{}"}})
    safe: list[_Step] = [
        TextDelta(half),
        ReasoningDelta(half),
        indexed,
        identified,
        unkeyed,
        ready,
        identified,
        unkeyed,
    ]
    inner = _ScriptedProvider([[*safe, indexed]])
    seen: list[StreamEvent] = []

    with pytest.raises(ProviderUnavailable, match="tool_args: period 1") as raised:
        await drain_into(seen, WrappedProvider(inner, stream_guard_stream), _request())

    assert raised.value.code == STREAM_DEGENERATE
    assert seen == safe


_REPEATING_ARGS = StreamProgress(produced_work=True, tool_args="x" * (2 * _GUARD_WINDOW + 1), tool_call_key=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("first_code", [STREAM_DEGENERATE, STREAM_STALLED])
async def test_uncommitted_argument_loop_shares_the_one_immediate_stall_retry(first_code: str) -> None:
    key = "synthetic-provider-item-id"
    repeating: list[_Step] = [replace(_REPEATING_ARGS, tool_call_key=key), _turn()]
    stalled: list[_Step] = [
        ProviderUnavailable("Model stream stalled", provider=_IDENTITY.provider, code=STREAM_STALLED),
    ]
    inner = _ScriptedProvider([stalled if first_code == STREAM_STALLED else repeating, repeating])

    with capture_logs() as logs, pytest.raises(ProviderUnavailable) as raised:
        await drain(pipeline_provider(inner), _request())

    assert (raised.value.code, len(inner.requests), inner.closed) == (STREAM_DEGENERATE, 2, 2)
    assert key not in repr((str(raised.value), logs))
    assert "tool_args: period 1" in str(raised.value)
    assert [entry["channel"] for entry in logs if entry["event"] == "stream_repetition_detected"] == ["tool_args"] * (
        2 if first_code == STREAM_DEGENERATE else 1
    )
    [retry] = [entry for entry in logs if entry["event"] == "provider_request_retried"]
    assert (retry["reason"], retry["delay_seconds"]) == (first_code, 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("delta", [TextDelta, ReasoningDelta])
async def test_committed_repetition_interrupts_without_retry(delta: type[TextDelta | ReasoningDelta]) -> None:
    piece = delta("x" * (_GUARD_WINDOW // 2))
    inner = _ScriptedProvider([[piece, piece, _turn()]])
    calls: list[ProviderCall] = []
    request = replace(_request(), provider_call_sink=ProviderCallSink(record=calls.append))
    seen: list[StreamEvent] = []

    with pytest.raises(ProviderUnavailable) as raised:
        await drain_into(seen, pipeline_provider(inner), request)

    assert (raised.value.code, seen, len(inner.requests), inner.closed) == (STREAM_DEGENERATE, [piece], 1, 1)
    [call] = calls
    assert (call.outcome, call.cost_unknown) == ("interrupted", True)


@pytest.mark.asyncio
async def test_uncommitted_repetition_fails_over_but_does_not_cool_down_the_route() -> None:
    primary = _ScriptedProvider([[_REPEATING_ARGS], [_REPEATING_ARGS], [_turn("primary")]])
    backup = _ScriptedProvider([[_turn("backup")]])
    provider = WrappedProvider(
        pipeline_provider(primary),
        partial(
            fallback_stream,
            model_name="primary",
            chain=(ChainModel("backup", None, lambda: backup, "repetition-backup"),),
            cooldown_key="repetition-primary",
        ),
    )

    assert (await complete(provider, _request())).content == "backup"
    assert (await complete(provider, _request())).content == "primary"


# --- Composition ----------------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_composed_pipeline_drains_with_complete() -> None:
    inner = _ScriptedProvider([[_transient()], [TextDelta("done"), _turn()]])
    provider = pipeline_provider(inner)

    turn = await complete(provider, ModelRequest(messages=[_user()]))

    assert (turn.content, turn.stop_reason, len(inner.requests)) == ("done", "end", 2)
    assert provider.identity == inner.identity


@pytest.mark.asyncio
async def test_a_guidance_retry_after_a_media_fallback_does_not_resend_the_rejected_media() -> None:
    rejection = InvalidRequest("Unsupported mime type: image/png", provider="Scripted", status_code=400)
    inner = _ScriptedProvider([[rejection], [_malformed()], [TextDelta("done"), _turn()]])

    turn = await complete(pipeline_provider(inner), ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    assert (turn.content, len(inner.requests)) == ("done", 3)
    assert [request.messages[0].images for request in inner.requests] == [[_image()], None, None]
    assert inner.requests[2].messages[-1].content == _MALFORMED_FUNCTION_CALL_GUIDANCE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rejection",
    [
        InvalidRequest("This model does not support image input", provider="Scripted", status_code=400),
        _malformed(),
    ],
    ids=["media-retry", "guidance-retry"],
)
async def test_reported_usage_always_sums_to_the_finished_turn(rejection: ProviderError) -> None:
    """Usage of transient retries inside a media or guidance retry is counted once, in reports and final metrics."""
    inner = _ScriptedProvider(
        [
            [UsageReported(MessageMetrics(tokens=TokenCounts(input_tokens=5))), _transient()],
            [UsageReported(MessageMetrics(tokens=TokenCounts(input_tokens=7))), rejection],
            [
                UsageReported(MessageMetrics(tokens=TokenCounts(input_tokens=10))),
                _turn(usage=MessageMetrics(tokens=TokenCounts(input_tokens=10))),
            ],
        ],
    )
    provider = pipeline_provider(inner)

    events = await drain(provider, ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    reported = sum(event.usage.tokens.input_tokens for event in events if isinstance(event, UsageReported))
    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    assert reported == finished.message.metrics.tokens.input_tokens == 22


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _transient(),
        InvalidRequest("This model does not support image input", provider="Scripted", status_code=400),
        _malformed(),
    ],
    ids=["stream-retry", "media-retry", "guidance-retry"],
)
async def test_a_failed_attempts_partial_usage_is_counted_once_in_the_retried_turn(failure: ProviderError) -> None:
    """Usage an attempt reported only partially before it failed is settled as final once, then carried over.

    Claude reports a request's input and cache usage when its message starts and its full usage when it stops, so an
    attempt that fails in between was billed for what its partial report says.
    """
    started = MessageMetrics(
        tokens=TokenCounts(
            input_tokens=12,
            output_tokens=1,
            total_tokens=13,
            cache_read_tokens=900,
            cache_write_tokens=40,
        ),
    )
    restarted = MessageMetrics(
        tokens=TokenCounts(input_tokens=12, output_tokens=1, total_tokens=13, cache_read_tokens=940),
    )
    final = MessageMetrics(
        tokens=TokenCounts(input_tokens=12, output_tokens=30, total_tokens=42, cache_read_tokens=940),
    )
    inner = _ScriptedProvider(
        [
            [UsageReported(started, final=False), StreamProgress(), failure],
            [UsageReported(restarted, final=False), TextDelta("done"), UsageReported(final), _turn(usage=final)],
        ],
    )
    provider = pipeline_provider(inner)

    events = await drain(provider, ModelRequest(messages=[_user(_PROMPT, images=[_image()])]))

    reports = [(event.usage, event.final, event.sums_attempts) for event in events if isinstance(event, UsageReported)]
    # The retry's reports are marked, since with them the request's reports add up both attempts.
    assert reports == [(started, False, False), (started, True, False), (restarted, False, True), (final, True, True)]
    finished = events[-1]
    assert isinstance(finished, TurnCompleted)
    assert finished.message.metrics.to_dict() == {
        "input_tokens": 24,
        "output_tokens": 31,
        "total_tokens": 55,
        "cache_read_tokens": 1840,
        "cache_write_tokens": 40,
    }
    assert finished.message.meta.aggregate_usage is True


@pytest.mark.asyncio
async def test_a_run_whose_retried_request_fails_again_stores_each_attempts_partial_usage_once() -> None:
    """The run's error record counts the settled partial usage of the failed attempt beside the retry's own."""
    saved: list[RunRecord] = []

    async def persist(record: RunRecord) -> None:
        saved.append(record)

    rejection = InvalidRequest("The request was rejected", provider="Scripted", status_code=400)
    inner = _ScriptedProvider(
        [
            [
                UsageReported(
                    MessageMetrics(tokens=TokenCounts(input_tokens=5, total_tokens=5, cache_read_tokens=40)),
                    final=False,
                ),
                _transient(),
            ],
            [
                UsageReported(
                    MessageMetrics(tokens=TokenCounts(input_tokens=6, total_tokens=6, cache_read_tokens=40)),
                    final=False,
                ),
                rejection,
            ],
        ],
    )
    spec = AgentSpec(
        id="code",
        name="Code",
        model=WrappedProvider(inner, retrying_stream),
        system_messages=(),
        toolkits=(),
    )

    with pytest.raises(InvalidRequest, match="rejected"):
        async for _ in run_agent(
            spec,
            [_user()],
            ctx=RunContext(run_id="run", session=UnstoredSession("session")),
            persist=persist,
            request_template=EMPTY_REQUEST,
        ):
            pass

    [record] = saved
    assert record.status is RunStatus.error
    assert record.messages[-1].metrics.to_dict() == {"input_tokens": 11, "total_tokens": 11, "cache_read_tokens": 80}
    # The kept usage sums both attempts, so it reads as no single request's.
    assert record.messages[-1].meta.aggregate_usage is True
    assert (record.metrics.tokens.input_tokens, record.metrics.tokens.cache_read_tokens) == (11, 80)


@pytest.mark.asyncio
async def test_a_run_cancelled_during_the_retried_request_keeps_the_failed_attempts_partial_usage() -> None:
    """The cancelled run settles the failed attempt's partial input and cache tokens beside the retry's own report."""
    streaming = asyncio.Event()
    saved: list[RunRecord] = []

    async def persist(record: RunRecord) -> None:
        saved.append(record)

    async def wait_to_be_cancelled() -> None:
        streaming.set()
        await asyncio.get_running_loop().create_future()

    started = MessageMetrics(
        tokens=TokenCounts(input_tokens=12, total_tokens=12, cache_read_tokens=900, cache_write_tokens=40),
    )
    restarted = MessageMetrics(
        tokens=TokenCounts(input_tokens=12, output_tokens=1, total_tokens=13, cache_read_tokens=940),
    )
    inner = _ScriptedProvider(
        [
            [UsageReported(started, final=False), _transient()],
            [UsageReported(restarted, final=False), Await(wait_to_be_cancelled)],
        ],
    )
    spec = AgentSpec(
        id="code",
        name="Code",
        model=WrappedProvider(inner, retrying_stream),
        system_messages=(),
        toolkits=(),
    )

    async def consume() -> None:
        async for _ in run_agent(
            spec,
            [_user()],
            ctx=RunContext(run_id="run", session=UnstoredSession("session")),
            persist=persist,
            request_template=EMPTY_REQUEST,
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(streaming.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    [record] = saved
    assert record.status is RunStatus.cancelled
    assert record.messages[-1].metrics.to_dict() == {
        "input_tokens": 24,
        "output_tokens": 1,
        "total_tokens": 25,
        "cache_read_tokens": 1840,
        "cache_write_tokens": 40,
    }
    assert record.messages[-1].meta.aggregate_usage is True
    assert (
        record.metrics.tokens.input_tokens,
        record.metrics.tokens.cache_read_tokens,
        record.metrics.tokens.cache_write_tokens,
    ) == (
        24,
        1840,
        40,
    )


@pytest.mark.asyncio
async def test_sticky_replay_recovery_runs_off_the_event_loop() -> None:
    """Sticky replay recovery inspects message digests synchronously, so retry offloads it to a worker thread."""
    event_loop_thread = threading.get_ident()
    recovery_threads: list[int] = []
    base = ModelRequest(messages=[_user()])

    def recover(request: ModelRequest, _error: ProviderError) -> ModelRequest:
        recovery_threads.append(threading.get_ident())
        return replace(request, strip_encrypted_replay=True)

    inner = _ScriptedProvider(
        [[InvalidRequest("sticky upstream", provider="Scripted", status_code=400)], [_turn()]],
        capabilities=Capabilities(sticky_replay_recovery=recover),
    )
    provider = WrappedProvider(inner, retrying_stream)

    finished = (await drain(provider, base))[-1]

    assert isinstance(finished, TurnCompleted)
    assert len(inner.requests) == 2
    assert inner.requests[1].strip_encrypted_replay is True
    assert recovery_threads
    assert all(tid != event_loop_thread for tid in recovery_threads)
