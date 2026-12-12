"""One-shot helper model calls: one request without the caller's tools, optionally read into a structured-output schema.

Routing, team-mode selection, thread summaries, room topics, knowledge-graph extraction, memory
flushes, and voice normalization each send one request like this.
Provider errors propagate as ``mindroom.llm.errors`` exceptions instead of becoming an errored run.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel

from mindroom.agent_loop.prompt import join_sections
from mindroom.agent_loop.structured import output_format_prompt, parse_structured, structured_answer_text
from mindroom.llm.errors import ModelSafeguardRefusal
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import ModelRequest, ProviderCallSink, RequestOverrides, complete, count_turn_usage
from mindroom.llm.usage import HelperUsage, MessageMetrics, RequestUsage, RunMetrics
from mindroom.logging_config import get_logger
from mindroom.usage.evidence import unsplit_boundary

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.llm.provider import ModelProvider, StopReason, ToolChoice
    from mindroom.llm.usage import ProviderCall

logger = get_logger(__name__)

_NO_OVERRIDES = RequestOverrides()


@dataclass(frozen=True, slots=True, kw_only=True)
class HelperResult[T: BaseModel]:
    """One helper call's answer and what the call used.

    ``content`` is the answer read into the requested schema, or its text when no schema was requested or the text
    does not validate, so callers check ``isinstance``.
    """

    content: T | str
    usage: HelperUsage
    stop_reason: StopReason | None = None
    fallback_model: str | None = None


def _refusal_usage(error: ModelSafeguardRefusal, default_model: str, run_id: str, started_at: float) -> HelperUsage:
    model, provider = error.model_id or default_model, error.provider
    calls, usage = error.provider_calls, error.usage
    metrics = RunMetrics()
    metrics.add(usage, model_id=model, provider=provider)
    # The last completed dispatch may already report the refusal's counters.
    prior = calls
    if (
        calls
        and (last := calls[-1]).outcome == "completed"
        and (last.provider, last.model_id, last.tokens) == (provider, model, usage.tokens)
    ):
        prior = calls[:-1]
    for call in prior:
        if call.tokens is not None and call.model_id is not None:
            metrics.add(MessageMetrics(tokens=call.tokens), model_id=call.model_id, provider=call.provider)
    requests = ()
    if not calls and usage.reported and unsplit_boundary(provider) == "request":
        requests = (RequestUsage(created_at=started_at, metrics=usage, model=ModelProvenance(model, provider)),)
    return HelperUsage(
        run_id=run_id,
        model=model,
        provider=provider,
        metrics=metrics,
        requests=requests,
        provider_calls=calls,
        created_at=started_at,
    )


async def complete_prompt[T: BaseModel](
    provider: ModelProvider,
    prompt: str,
    *,
    instructions: Sequence[str] = (),
    schema: type[T] | None = None,
    overrides: RequestOverrides = _NO_OVERRIDES,
    tool_choice: ToolChoice | None = None,
    run_id: str | None = None,
) -> HelperResult[T]:
    """Send ``prompt`` as one request under a system message of the caller's ``instructions``, each as written.

    The instructions join with one blank line between them. Returns the answer with the call's usage, under ``run_id``
    when given, which the caller records (``helper_usage.py``). A safeguard refusal raises with the same accounting
    input on the exception.
    ``schema`` asks for structured output the way ``provider`` supports it: a ``forced_tool`` route answers with a
    forced tool call, and a JSON-mode route also gets the JSON prompt at the end of the system message.
    """
    system = join_sections((*instructions, output_format_prompt(provider.capabilities, schema)))
    messages = (*([Message(role="system", content=system)] if system else []), Message(role="user", content=prompt))
    usage_id = run_id or str(uuid4())
    provider_calls: list[ProviderCall] = []
    started = perf_counter()
    request = ModelRequest(
        messages=messages,
        output_schema=schema,
        tool_choice=tool_choice,
        overrides=overrides,
        provider_call_sink=ProviderCallSink(record=provider_calls.append, run_id=usage_id),
    )
    try:
        turn = await complete(provider, request)
    except ModelSafeguardRefusal as error:
        error.provider_calls = tuple(provider_calls) or error.provider_calls
        error.helper_usage = _refusal_usage(error, provider.identity.id, usage_id, messages[-1].created_at)
        raise
    reply = turn.message
    capabilities = turn.capabilities or provider.capabilities
    metrics = RunMetrics(duration=perf_counter() - started)
    answered = count_turn_usage(metrics, turn, provider.identity)
    text = turn.content if schema is None else structured_answer_text(turn, capabilities)
    lenient = capabilities.structured_output == "json_mode"
    parsed = None if schema is None else parse_structured(text, schema, lenient=lenient)
    if schema is not None and parsed is None:
        logger.warning("helper_structured_output_unparsed", schema=schema.__name__)
    requests = ()
    if turn.usage.reported and not reply.meta.aggregate_usage:
        model = ModelProvenance(answered.id, answered.provider)
        requests = (RequestUsage(created_at=reply.created_at, metrics=turn.usage, model=model),)
    usage = HelperUsage(
        run_id=usage_id,
        model=answered.id,
        provider=answered.provider,
        metrics=metrics,
        requests=requests,
        provider_calls=tuple(provider_calls),
    )
    return HelperResult(
        content=text if parsed is None else parsed,
        usage=usage,
        stop_reason=turn.stop_reason,
        fallback_model=reply.meta.fallback_model,
    )


__all__ = ["HelperResult", "complete_prompt"]
