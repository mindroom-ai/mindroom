"""One-shot helper calls send one tool-less request and return the answer with the call's usage."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import pytest
from pydantic import BaseModel
from structlog.testing import capture_logs

from mindroom.agent_loop.helper import complete_prompt, complete_prompt_with_failed_usage
from mindroom.agent_loop.structured import output_format_prompt
from mindroom.llm.errors import QUOTA_EXHAUSTED, ModelSafeguardRefusal, ProviderError, ProviderUnavailable
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    STRUCTURED_OUTPUT_TOOL,
    Capabilities,
    ModelIdentity,
    ModelRequest,
    RequestOverrides,
    StreamEvent,
    TextDelta,
    TurnCompleted,
    UsageReported,
)
from mindroom.llm.usage import MessageMetrics, TokenCounts
from mindroom.providers.assistant_turn import _stamp_model
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from tests.agno_parity.golden_files import turn_message
from tests.fakes.request_sizing import PlainRequestSizing
from tests.fakes.scripted_model import ScriptedModel
from tests.fakes.token_counter import fake_token_counter
from tests.scripted_agent_helpers import raising

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.llm.provider import StructuredOutput, TokenCounter
    from mindroom.llm.usage import HelperUsage

IDENTITY = ModelIdentity(id="claude-sonnet-5-5", provider="Anthropic")
LUNA = ModelIdentity(id="gpt-6-luna", provider="OpenAI")
_ANSWERED_AT = 1_790_000_000


@dataclass
class _RecordingProvider(PlainRequestSizing):
    """Answer every request with one canned turn, stamped as an adapter stamps it, and keep the requests."""

    answer: str
    capabilities: Capabilities = field(default_factory=Capabilities)
    identity: ModelIdentity = IDENTITY
    native_history_route: None = None
    token_counter: TokenCounter = field(default_factory=fake_token_counter)
    model_params: dict[str, object] = field(default_factory=dict)
    finish: bool = True
    sums_attempts: bool = False
    requests: list[ModelRequest] = field(default_factory=list)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        self.requests.append(request)
        # A ``forced_tool`` route answers a structured request with the forced call, its arguments the answer.
        forced = request.output_schema is not None and self.capabilities.structured_output == "forced_tool"
        if not forced:
            yield TextDelta(self.answer)
        if not self.finish:
            return
        usage = MessageMetrics(tokens=TokenCounts(input_tokens=12, output_tokens=5, total_tokens=17))
        yield UsageReported(usage)
        call = {
            "id": "call-1",
            "type": "function",
            "function": {"name": STRUCTURED_OUTPUT_TOOL, "arguments": self.answer},
        }
        message = (
            Message(role="assistant", tool_calls=[call], metrics=usage, created_at=_ANSWERED_AT)
            if forced
            else Message(role="assistant", content=self.answer, metrics=usage, created_at=_ANSWERED_AT)
        )
        if self.sums_attempts:
            # The retrying stage marks a finished turn whose usage adds up failed attempts.
            message.meta = MessageMeta(aggregate_usage=True)
        _stamp_model(message, self.identity)
        yield TurnCompleted(message=message, stop_reason="end")


class _Verdict(BaseModel):
    answer: str
    confidence: int | None = None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("structured_output", "json_prompt"),
    [("native", False), ("json_schema", False), ("forced_tool", False), ("json_mode", True)],
)
async def test_a_prompt_is_sent_under_its_instructions_as_written(structured_output: str, *, json_prompt: bool) -> None:
    """Each instruction goes verbatim, a blank line apart, and the JSON prompt follows on JSON-mode routes."""
    capabilities = Capabilities(structured_output=structured_output)
    provider = _RecordingProvider(answer='{"answer": "yes"}', capabilities=capabilities)

    result = await complete_prompt(
        provider,
        "Is it raining?",
        instructions=["Decide.", "- Answer briefly.\n- Use the evidence."],
        schema=_Verdict,
        run_id="decide-1",
    )

    assert result.content == _Verdict(answer="yes")
    assert result.usage.run_id == "decide-1"
    [request] = provider.requests
    json_tail = f"\n\n{output_format_prompt(capabilities, _Verdict)}" if json_prompt else ""
    assert [turn_message(message) for message in request.messages] == [
        turn_message(Message(role="system", content=f"Decide.\n\n- Answer briefly.\n- Use the evidence.{json_tail}")),
        turn_message(Message(role="user", content="Is it raining?")),
    ]
    assert request.output_schema is _Verdict


@pytest.mark.asyncio
async def test_a_prompt_without_a_schema_returns_text_with_the_callers_overrides() -> None:
    """Without a schema nothing asks for JSON, and the caller's overrides reach the request."""
    provider = _RecordingProvider(answer="Noted.")
    overrides = RequestOverrides(temperature=0.2)

    result = await complete_prompt(
        provider,
        "Remember aisle seats.",
        instructions=["Extract memories."],
        overrides=overrides,
    )

    assert result.content == "Noted."
    [request] = provider.requests
    assert request.messages[0].content == "Extract memories."
    assert (request.output_schema, request.overrides) == (None, overrides)


@pytest.mark.asyncio
async def test_a_text_answer_returns_its_text_and_the_calls_usage() -> None:
    """Without a schema the answer is the text, and the usage names the model and holds its one request's report."""
    provider = _RecordingProvider(answer="The user prefers aisle seats.", identity=LUNA)

    result = await complete_prompt(
        provider,
        "Conversation excerpt: ...",
        instructions=["Extract durable memories."],
        run_id="flush-1",
    )

    assert result.content == "The user prefers aisle seats."
    usage = result.usage
    assert (usage.run_id, usage.model, usage.provider) == ("flush-1", "gpt-6-luna", "OpenAI")
    totals = usage.metrics.to_dict()
    assert (totals["input_tokens"], totals["output_tokens"], totals["total_tokens"]) == (12, 5, 17)
    [details] = totals["details"]["model"]
    assert (details["id"], details["provider"], details["total_tokens"]) == ("gpt-6-luna", "OpenAI", 17)
    [request] = usage.requests
    assert request.model == ModelProvenance(model_id="gpt-6-luna", provider="OpenAI")
    assert (request.created_at, request.metrics.tokens.total_tokens) == (_ANSWERED_AT, 17)


@pytest.mark.asyncio
async def test_a_retried_request_counts_toward_the_usage_but_is_not_listed_as_a_request() -> None:
    """A reply whose usage sums retried attempts describes no one request, so only the totals count it."""
    provider = _RecordingProvider(answer="ok", sums_attempts=True)

    result = await complete_prompt(provider, "Thread: ...", instructions=["Summarize."])

    assert result.usage.metrics.tokens.total_tokens == 17
    assert result.usage.requests == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("structured_output", ["native", "json_schema", "forced_tool", "json_mode"])
async def test_a_structured_answer_is_read_into_the_schema(structured_output: str) -> None:
    """The request asks for the schema the provider's way, and the answer comes back as the model."""
    capabilities = Capabilities(structured_output=structured_output)
    provider = _RecordingProvider(answer='{"answer": "yes"}', capabilities=capabilities)

    result = await complete_prompt(provider, "Is it raining?", instructions=["Decide."], schema=_Verdict)

    assert result.content == _Verdict(answer="yes")
    [request] = provider.requests
    assert request.output_schema is _Verdict


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("structured_output", "repaired"),
    [("native", False), ("json_schema", False), ("forced_tool", False), ("json_mode", True)],
)
async def test_only_a_json_mode_answer_is_repaired(structured_output: str, *, repaired: bool) -> None:
    """A fenced answer is repaired only on a JSON-mode route; a route that enforces the schema is read strictly."""
    fenced = '```json\n{"answer": "yes"}\n```'
    provider = _RecordingProvider(answer=fenced, capabilities=Capabilities(structured_output=structured_output))

    result = await complete_prompt(provider, "Is it raining?", instructions=["Decide."], schema=_Verdict)

    assert result.content == (_Verdict(answer="yes") if repaired else fenced)


@pytest.mark.asyncio
async def test_an_unreadable_structured_answer_stays_text() -> None:
    """An answer that does not validate is returned as its text, so callers that check the type fall back."""
    provider = _RecordingProvider(answer="I cannot decide.")

    with capture_logs() as logs:
        result = await complete_prompt(provider, "?", instructions=["Decide."], schema=_Verdict)

    assert result.content == "I cannot decide."
    assert {"event": "helper_structured_output_unparsed", "schema": "_Verdict", "log_level": "warning"} in logs


@pytest.mark.asyncio
async def test_a_request_carries_the_callers_overrides_and_no_tools() -> None:
    """Per-call overrides reach the request, and a helper request offers no tools."""
    provider = _RecordingProvider(answer="ok")
    overrides = RequestOverrides(temperature=0.2, transient_retries="caller")

    await complete_prompt(provider, "Thread: ...", instructions=["Summarize."], overrides=overrides)

    [request] = provider.requests
    assert (request.overrides, request.tools, request.tool_choice, request.output_schema) == (
        overrides,
        (),
        None,
        None,
    )


@pytest.mark.asyncio
async def test_a_stream_that_never_finishes_its_turn_raises() -> None:
    """A provider stream that ends without a finished turn is a provider error, not an empty answer."""
    provider = _RecordingProvider(answer="partial", finish=False)

    with pytest.raises(ProviderUnavailable, match="without completing the turn"):
        await complete_prompt(provider, "Thread: ...", instructions=["Summarize."])


@pytest.mark.asyncio
@pytest.mark.parametrize("run_id", [None, "helper-1"])
async def test_a_refusal_preserves_its_error_and_reports_helper_usage(run_id: str | None) -> None:
    """Direct adapter refusals use the helper's run ID and answering route even without dispatch telemetry."""
    raw = MessageMetrics(tokens=TokenCounts(input_tokens=12).with_totals())
    error = ModelSafeguardRefusal(provider=LUNA.provider, usage=raw, provider_code="safety")
    provider = ScriptedModel([[raising(error)]], identity=LUNA)
    failed_usage: list[HelperUsage] = []

    with pytest.raises(ModelSafeguardRefusal, match="blocked the response") as refused:
        await complete_prompt_with_failed_usage(
            provider,
            "Edit this draft",
            run_id=run_id,
            on_failed_usage=failed_usage.append,
        )

    assert refused.value is error
    assert (error.usage, error.provider_code, error.model_id, error.provider_calls) == (raw, "safety", None, ())
    [request] = provider.requests
    sink = request.provider_call_sink
    [usage] = failed_usage
    assert sink is not None
    assert usage.run_id
    assert usage.run_id == sink.run_id
    if run_id is not None:
        assert usage.run_id == run_id
    assert (usage.model, usage.provider, usage.metrics.tokens) == (LUNA.id, LUNA.provider, raw.tokens)
    [snapshot] = usage.requests
    assert snapshot.metrics is raw
    assert snapshot.model == ModelProvenance(LUNA.id, LUNA.provider)
    assert snapshot.created_at == usage.created_at


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("from_mode", "to_mode", "fallback_identity", "raw_answer", "expected", "expect_json_prompt"),
    [
        (
            "native",
            "forced_tool",
            ModelIdentity(id="llama-4", provider="Groq"),
            '{"answer": "yes", "confidence": 9}',
            _Verdict(answer="yes", confidence=9),
            False,
        ),
        (
            "native",
            "json_mode",
            LUNA,
            '```json\n{"answer": "no"}\n```',
            _Verdict(answer="no"),
            True,
        ),
        (
            "json_mode",
            "forced_tool",
            ModelIdentity(id="llama-4", provider="Groq"),
            '{"answer": "maybe"}',
            _Verdict(answer="maybe"),
            False,
        ),
    ],
    ids=["native-to-forced-tool", "native-to-json-mode", "json-mode-to-forced-tool"],
)
async def test_complete_prompt_fails_over_between_unlike_structured_output_providers(
    from_mode: StructuredOutput,
    to_mode: StructuredOutput,
    fallback_identity: ModelIdentity,
    raw_answer: str,
    expected: _Verdict,
    *,
    expect_json_prompt: bool,
) -> None:
    """Failing over between unlike structured-output routes adapts prompt & decoding and records the answering model."""
    quota = ProviderError("quota", provider="Codex", status_code=429, code=QUOTA_EXHAUSTED)
    primary = ScriptedModel(
        [[raising(quota)]],
        identity=ModelIdentity(id="gpt-6-sol", provider="Codex"),
        capabilities=Capabilities(structured_output=from_mode),
    )
    fallback = _RecordingProvider(
        answer=raw_answer,
        identity=fallback_identity,
        capabilities=Capabilities(structured_output=to_mode),
    )
    chained = WrappedProvider(
        primary,
        partial(
            fallback_stream,
            primary=ChainModel("primary", None, lambda: primary, "primary"),
            chain=(ChainModel("fallback", None, lambda: fallback, "fallback"),),
        ),
    )

    result = await complete_prompt(chained, "Is it raining?", instructions=["Decide."], schema=_Verdict, run_id="h-1")

    assert result.content == expected
    assert (result.usage.model, result.usage.provider) == (fallback_identity.id, fallback_identity.provider)
    [details] = result.usage.metrics.to_dict()["details"]["model"]
    assert (details["id"], details["provider"]) == (fallback_identity.id, fallback_identity.provider)
    system = str(fallback.requests[0].messages[0].content)
    if expect_json_prompt:
        assert "<json_schema>" in system
    else:
        assert system == "Decide."
