"""One-shot helper model calls: one request without the caller's tools, optionally read into a structured-output schema.

Routing, team-mode selection, thread summaries, room topics, knowledge-graph extraction, memory
flushes, and voice normalization each send one request like this.
Provider errors propagate as ``mindroom.llm.errors`` exceptions instead of becoming an errored run.
"""

from __future__ import annotations

from collections import defaultdict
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
from mindroom.llm.provider import (
    ModelRequest,
    ProviderCallSink,
    RequestOverrides,
    StreamTracker,
    complete,
    count_turn_usage,
)
from mindroom.llm.usage import HelperUsage, MessageMetrics, RequestUsage, RunMetrics, TokenCounts
from mindroom.logging_config import get_logger
from mindroom.usage.evidence import unsplit_boundary

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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


def _failed_usage(
    tracker: StreamTracker,
    error: BaseException,
    calls: tuple[ProviderCall, ...],
    run_id: str,
    started_at: float,
) -> HelperUsage | None:
    model, provider = tracker.identity.id, tracker.identity.provider
    prior, usage = tracker.prior_usage, tracker.reported.received
    if isinstance(error, ModelSafeguardRefusal):
        model, provider = error.model_id or model, error.provider
        prior = error.prior_usage  # complete() has already prepended the tracker's prior reports.
        usage = error.usage if error.usage.reported else usage
    metrics = RunMetrics()
    for identity, billed in prior:
        metrics.add(billed, model_id=identity.id, provider=identity.provider)
    if usage is not None and usage.reported:
        metrics.add(usage, model_id=model, provider=provider)
    observed = {(entry.provider, entry.id): entry.tokens for entry in (metrics.details or {}).get("model", ())}
    dispatched: defaultdict[tuple[str, str], TokenCounts] = defaultdict(TokenCounts)
    seen: set[str] = set()
    for call in calls:
        if call.provider_attempt_id not in seen and call.tokens is not None and call.model_id is not None:
            dispatched[call.provider, call.model_id] += call.tokens
            seen.add(call.provider_attempt_id)
    # Stream usage can already sum several dispatches, including failed ones. Only add the ledger's remainder.
    for (route, model_id), tokens in dispatched.items():
        missing = tokens - observed.get((route, model_id), TokenCounts())
        if remainder := {key: value for key, value in missing.to_dict().items() if value > 0}:
            metrics.add(MessageMetrics(tokens=TokenCounts(**remainder)), model_id=model_id, provider=route)
    if not metrics.reported and not calls:
        return None
    requests = ()
    if not calls and usage is not None and usage.reported and unsplit_boundary(provider) == "request":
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
    when given, which the caller records (``helper_usage.py``).
    ``schema`` asks for structured output the way ``provider`` supports it: a ``forced_tool`` route answers with a
    forced tool call, and a JSON-mode route also gets the JSON prompt at the end of the system message.
    """
    return await complete_prompt_with_failed_usage(
        provider,
        prompt,
        instructions=instructions,
        schema=schema,
        overrides=overrides,
        tool_choice=tool_choice,
        run_id=run_id,
    )


async def complete_prompt_with_failed_usage[T: BaseModel](
    provider: ModelProvider,
    prompt: str,
    *,
    instructions: Sequence[str] = (),
    schema: type[T] | None = None,
    overrides: RequestOverrides = _NO_OVERRIDES,
    tool_choice: ToolChoice | None = None,
    run_id: str | None = None,
    on_failed_usage: Callable[[HelperUsage], None] | None = None,
    repair_json: bool = True,
    system_prompt: str | None = None,
) -> HelperResult[T]:
    """Complete a helper request, reporting usage or dispatch evidence before re-raising a failure.

    Disable ``repair_json`` to validate one JSON answer, optionally fenced, without repairing or merging objects.
    Supply ``system_prompt`` to replace the composed system message verbatim, without appending JSON instructions.
    """
    system = system_prompt
    if system is None:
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
    tracker = StreamTracker(provider.identity)
    try:
        turn = await complete(provider, request, tracker=tracker)
    except BaseException as error:
        calls = tuple(provider_calls)
        if isinstance(error, ModelSafeguardRefusal):
            error.provider_calls = calls = calls or error.provider_calls
        if on_failed_usage is not None:
            failed_usage = _failed_usage(tracker, error, calls, usage_id, messages[-1].created_at)
            if failed_usage is not None:
                on_failed_usage(failed_usage)
        raise
    reply = turn.message
    capabilities = turn.capabilities or provider.capabilities
    metrics = RunMetrics(duration=perf_counter() - started)
    answered = count_turn_usage(metrics, turn, provider.identity)
    text = turn.content if schema is None else structured_answer_text(turn, capabilities)
    lenient = repair_json and capabilities.structured_output == "json_mode"
    parsed = (
        None if schema is None else parse_structured(text, schema, lenient=lenient, allow_fenced_json=not repair_json)
    )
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


__all__ = ["HelperResult", "complete_prompt", "complete_prompt_with_failed_usage"]
