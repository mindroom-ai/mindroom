"""Claude summaries go out as one tuned request and finish completely, on every Claude route."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import httpx2
import pytest

from mindroom.history.summary_call import (
    CompactionDeadline,
    CompactionSummaryIncompleteError,
    CompactionSummaryOutputLimitError,
    generate_compaction_summary,
    is_summary_timeout,
)
from mindroom.llm.errors import TRANSPORT_TIMEOUT, ModelSafeguardRefusal, ProviderError, ProviderUnavailable
from tests.providers.anthropic_family_support import isolated_provider_environment, provider_for, sse_reply
from tests.providers.golden_support import httpx2_transport, pipeline_provider

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.usage import MessageMetrics

pytestmark = pytest.mark.asyncio

_ROUTES = {
    "anthropic": {"provider": "anthropic", "id": "claude-sonnet-5", "extra_kwargs": {"api_key": "test-key"}},
    "vertexai_claude": {
        "provider": "vertexai_claude",
        "id": "claude-sonnet-5",
        "extra_kwargs": {"project_id": "demo-project", "region": "global"},
    },
    "bedrock_claude": {
        "provider": "bedrock_claude",
        "id": "anthropic.claude-sonnet-5",
        "extra_kwargs": {"aws_access_key": "test-access", "aws_secret_key": "test-secret", "aws_region": "us-east-1"},
    },
}


@pytest.fixture(autouse=True)
def _no_provider_environment() -> Iterator[None]:
    with isolated_provider_environment():
        yield


def _model(
    route: str,
    root: Path,
    respond: Callable[[httpx.Request], httpx.Response],
    **extra_kwargs: Any,  # noqa: ANN401
) -> ModelProvider:
    """Build the route's owned Claude adapter inside the request pipeline, answering with ``respond``."""
    config = json.loads(json.dumps(_ROUTES[route]))
    config["extra_kwargs"].update(extra_kwargs)
    http_client = httpx2.AsyncClient(transport=httpx2_transport(respond))
    return pipeline_provider(provider_for(config, root, http_client))


def _response(*, output_tokens: int = 100, stop_reason: str = "end_turn") -> httpx.Response:
    return sse_reply(
        [{"type": "text", "text": "Project facts"}],
        stop_reason=stop_reason,
        usage={"input_tokens": 3000, "output_tokens": output_tokens},
    )


async def _summarize(model: ModelProvider, *, timeout_seconds: float = 10) -> str:
    return await generate_compaction_summary(
        model=model,
        summary_input="Conversation",
        summary_prompt="Summarize",
        deadline=CompactionDeadline(timeout_seconds),
        on_usage=None,
    )


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("raw_body", [False, True])
async def test_summary_rejects_output_capped_at_effective_request_limit(
    route: str,
    tmp_path: Path,
    *,
    raw_body: bool,
) -> None:
    """A lower authored wire cap must never turn a truncated summary into a durable success."""
    params = {"extra_body": {"max_tokens": 1024}} if raw_body else {"max_tokens": 1024}
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _response(stop_reason="max_tokens")

    with pytest.raises(CompactionSummaryOutputLimitError):
        await _summarize(_model(route, tmp_path, respond, request_params=params))
    assert requests[0]["max_tokens"] == 1024


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("raw_body", [False, True])
async def test_summary_leaves_out_authored_thinking_and_the_prompt_cache(
    route: str,
    tmp_path: Path,
    *,
    raw_body: bool,
) -> None:
    """Thinking authored anywhere is left out, other authored fields stay, and the system prompt has no cache marker."""
    authored = {"thinking": {"type": "adaptive"}, "max_tokens": 1024, "metadata": {"user_id": "summary-user"}}
    params = {"extra_body": authored} if raw_body else authored
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _response()

    model = _model(
        route,
        tmp_path,
        respond,
        request_params=params,
        thinking={"type": "adaptive", "display": "summarized"},
        cache_system_prompt=True,
    )

    assert await _summarize(model) == "Project facts"
    [body] = requests
    assert "thinking" not in body
    assert body["metadata"] == {"user_id": "summary-user"}
    assert body["system"] == [{"type": "text", "text": "Summarize"}]
    assert authored["thinking"] == {"type": "adaptive"}


@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_summary_uses_an_authored_provider_timeout_shorter_than_the_deadline(route: str, tmp_path: Path) -> None:
    """A provider timeout the model authors still applies under a longer compaction deadline."""
    timeouts: list[dict[str, float]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"])
        return _response()

    await _summarize(_model(route, tmp_path, respond, timeout=3.0), timeout_seconds=600)

    assert timeouts[0]["read"] == 3.0


@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_a_summary_whose_transport_times_out_fails_as_a_timeout(route: str, tmp_path: Path) -> None:
    """The SDK's timeout error keeps the transport timeout's code, so compaction reports a timeout."""

    def respond(request: httpx2.Request) -> httpx.Response:
        msg = "The read operation timed out"
        raise httpx2.ReadTimeout(msg, request=request)

    with pytest.raises(ProviderUnavailable) as raised:
        await _summarize(_model(route, tmp_path, respond))
    assert raised.value.code == TRANSPORT_TIMEOUT
    assert is_summary_timeout(raised.value)


@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_summary_single_attempt_disables_authored_sdk_retries(route: str, tmp_path: Path) -> None:
    """The outer compaction retry policy owns retries, whatever retry budget the model authors."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(503, json={"type": "error", "error": {"type": "api_error", "message": "unavailable"}})

    with pytest.raises(ProviderError):
        await _summarize(_model(route, tmp_path, respond, client_params={"max_retries": 2}))
    assert len(requests) == 1


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("stop_reason", ["end_turn", "stop_sequence", "model_context_window_exceeded"])
async def test_summary_uses_stop_reason_and_raw_body_precedence(route: str, stop_reason: str, tmp_path: Path) -> None:
    """A normal stop at the cap is complete; a context stop below it is cut off."""
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _response(
            output_tokens=1024 if stop_reason in {"end_turn", "stop_sequence"} else 100,
            stop_reason=stop_reason,
        )

    model = _model(route, tmp_path, respond, request_params={"max_tokens": 4096, "extra_body": {"max_tokens": 1024}})
    if stop_reason in {"end_turn", "stop_sequence"}:
        assert await _summarize(model) == "Project facts"
    else:
        with pytest.raises(CompactionSummaryOutputLimitError):
            await _summarize(model)
    assert requests[0]["max_tokens"] == 1024


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize(
    ("stop_reason", "expected_error"),
    [
        ("pause_turn", CompactionSummaryIncompleteError),
        ("tool_use", CompactionSummaryIncompleteError),
        ("a_reason_claude_adds_later", CompactionSummaryIncompleteError),
        ("refusal", ModelSafeguardRefusal),
    ],
)
async def test_summary_rejects_unfinished_or_refused_text(
    route: str,
    stop_reason: str,
    expected_error: type[Exception],
    tmp_path: Path,
) -> None:
    """Partial text is not a complete summary; provider refusals retain their own error."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _response(stop_reason=stop_reason)

    with pytest.raises(expected_error):
        await _summarize(_model(route, tmp_path, respond))
    assert len(requests) == 1


@pytest.mark.parametrize("route", sorted(_ROUTES))
async def test_a_refused_summary_still_records_its_usage(route: str, tmp_path: Path) -> None:
    """The refused response was billed, so its usage counts before the refusal reaches the compaction."""
    recorded: list[MessageMetrics] = []

    async def on_usage(_identity: object, usage: MessageMetrics, **_attempt_details: object) -> None:
        recorded.append(usage)

    model = _model(route, tmp_path, lambda _request: _response(output_tokens=7, stop_reason="refusal"))
    with pytest.raises(ModelSafeguardRefusal):
        await generate_compaction_summary(
            model=model,
            summary_input="Conversation",
            summary_prompt="Summarize",
            deadline=CompactionDeadline(10),
            on_usage=on_usage,
        )
    assert [(usage.tokens.input_tokens, usage.tokens.output_tokens) for usage in recorded] == [(3000, 7)]


@pytest.mark.parametrize("route", sorted(_ROUTES))
@pytest.mark.parametrize("stop_reason", ["end_turn", "max_tokens"])
@pytest.mark.parametrize("thinking", ["Thinking about the task.", ""], ids=["thinking", "omitted-thinking"])
async def test_reasoning_only_summary_distinguishes_refusal_from_output_limit(
    route: str,
    stop_reason: str,
    thinking: str,
    tmp_path: Path,
) -> None:
    """Claude completed without visible text, unless an explicit cap cut off the response."""
    recorded: list[tuple[ModelIdentity, MessageMetrics]] = []

    async def on_usage(identity: ModelIdentity, usage: MessageMetrics, **_attempt_details: object) -> None:
        recorded.append((identity, usage))

    def respond(_request: httpx.Request) -> httpx.Response:
        return sse_reply(
            [{"type": "thinking", "thinking": thinking, "signature": "signed"}],
            stop_reason=stop_reason,
            usage={"input_tokens": 3000, "output_tokens": 27},
        )

    model = _model(route, tmp_path, respond)
    error = ModelSafeguardRefusal if stop_reason == "end_turn" else CompactionSummaryOutputLimitError
    with pytest.raises(error) as raised:
        await generate_compaction_summary(
            model=model,
            summary_input="Conversation",
            summary_prompt="Summarize",
            deadline=CompactionDeadline(10),
            on_usage=on_usage,
        )
    [(identity, usage)] = recorded
    assert (identity.id, identity.provider) == (model.identity.id, model.identity.provider)
    assert (usage.tokens.input_tokens, usage.tokens.output_tokens) == (3000, 27)
    if isinstance(refusal := raised.value, ModelSafeguardRefusal):
        assert (refusal.model_id, refusal.provider, refusal.usage) == (identity.id, identity.provider, usage)
