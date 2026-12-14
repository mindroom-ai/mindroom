"""Execute a priced, proven refresh without changing the conversation or generating a reply."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.budgets.pricing import model_prices
from mindroom.file_locks import touch_file_version
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.history import idle_compaction
from mindroom.history.idle_policy import supports_refresh
from mindroom.history.warm_replay import pin_warm_answer_dispatch, resolve_warm_replay
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.provider import ProviderCallSink, ReportedUsage, TurnCompleted, answering_identity
from mindroom.llm.usage import HelperUsage, RequestUsage, RunMetrics
from mindroom.logging_config import get_logger
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.usage.settlement import price_run_usage

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.warm_frames import WarmCacheLease
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import SessionWarmKey
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import ProviderCall

__all__ = ["keep_warm_idle_scope"]

logger = get_logger(__name__)


async def keep_warm_idle_scope(  # noqa: C901 - settle every dispatch before accepting local warmth
    context: ScopeSessionContext,
    model: ModelProvider,
    config: Config,
    *,
    runs: Sequence[AnyRunRecord],
    answer: Message,
    lease: WarmCacheLease,
    covered_tokens: int,
    session_hint: SessionWarmKey | None,
    requester_id: str | None,
    timeout_seconds: float,
    check_current: Callable[[], None],
    clock: Callable[[], float],
    on_usage: Callable[[float | None, float], None],
) -> bool:
    """Reconstruct under the existing conversation lock, reserve at dispatch, and settle even paid misses."""
    caps = model.capabilities
    if (
        not caps.prompt_cache_prewarm
        or caps.prompt_cache_credential_version != lease.credential_version
        or not supports_refresh(caps.prompt_cache)
    ):
        return False
    replay = await asyncio.to_thread(resolve_warm_replay, context, model, lease, runs, now=clock())
    if replay is None:
        return False
    pinned, _ = pin_warm_answer_dispatch(model, answer, replay.request, clock, frame_key=lease.key)
    if pinned is None:
        return False
    started_at = None

    async def on_send(body: Mapping[str, object]) -> None:
        nonlocal started_at
        await pinned.on_send(body)
        check_current()
        if lease.stopped or not lease.is_current():
            msg = "idle_replay_superseded"
            raise WarmCacheUnavailableError(msg)
        lease.attempts += 1
        lease.stopped = True
        lease.touch = lease.session_hint = None
        started_at = clock()

    calls: list[ProviderCall] = []
    usage_id = uuid4().hex
    request = replace(
        pinned,
        prewarm=True,
        on_send=on_send,
        provider_call_sink=ProviderCallSink(record=calls.append, run_id=usage_id),
    )
    completed = None
    reported = ReportedUsage()
    cost = None
    try:
        events = model.stream(request)
        async with (
            asyncio.timeout(min(timeout_seconds, idle_compaction.IDLE_PROVIDER_MAX_TIMEOUT_SECONDS)),
            closing_async_stream(events),
        ):
            async for event in events:
                reported.observe(event)
                if isinstance(event, TurnCompleted):
                    completed = event
        finished_at = clock()
    except (ProviderError, WarmCacheUnavailableError, TimeoutError) as error:
        logger.info("Prompt cache keep-warm stopped", reason=type(error).__name__)
        return False
    finally:
        if started_at is not None:
            cost = await _record_ping_usage(
                context,
                completed,
                reported,
                calls,
                identity=model.identity,
                usage_id=usage_id,
                requester_id=requester_id,
                started_at=started_at,
                config=config,
                on_usage=on_usage,
            )
            if cost is not None:
                lease.spent += cost
    if (
        started_at is None
        or cost is None
        or completed is None
        or not lease.is_current()
        or not _confirmed_hit(completed, reported, calls, covered_tokens)
    ):
        return False
    lease.touch = started_at, finished_at
    lease.session_hint = session_hint
    lease.stopped = False
    for path, stat in replay.sidecars:
        if lease.is_current():
            await run_blocking_until_complete(partial(touch_file_version, path, stat, now=finished_at))
    return True


async def _record_ping_usage(
    context: ScopeSessionContext,
    completed: TurnCompleted | None,
    reported: ReportedUsage,
    calls: Sequence[ProviderCall],
    *,
    identity: ModelIdentity,
    usage_id: str,
    requester_id: str | None,
    started_at: float,
    config: Config,
    on_usage: Callable[[float | None, float], None],
) -> float | None:
    """Persist the actual attempts and notify the budget monitor even if persistence fails."""
    answer = completed.message if completed is not None else None
    billed = reported.received or (answer.metrics if answer is not None else None)
    identity = answering_identity(answer, identity) if answer is not None else identity
    entry = (
        RequestUsage(
            created_at=answer.created_at,
            metrics=answer.metrics,
            model=ModelProvenance(identity.id, identity.provider),
        )
        if answer is not None and not answer.meta.aggregate_usage
        else None
    )
    usage = HelperUsage(
        run_id=usage_id,
        model=identity.id,
        provider=identity.provider,
        metrics=RunMetrics(tokens=billed.tokens) if billed is not None else RunMetrics(),
        requests=(entry,) if entry is not None else (),
        provider_calls=tuple(calls),
        created_at=started_at,
    )
    cost, unknown, settled_calls = price_run_usage(
        usage.metrics,
        usage.provider_calls,
        model_provider=usage.provider,
        model_id=usage.model,
        prices=model_prices(config),
        requests=usage.requests,
    )
    usage = replace(usage, provider_calls=settled_calls)
    settled_cost = None if unknown else cost
    try:
        await record_helper_usage(
            usage,
            owner=HelperUsageOwner(context.storage_factory, context.session_id),
            kind="prompt_cache_keep_warm",
            requester_id=requester_id,
        )
    except Exception as error:
        logger.warning("Prompt cache keep-warm usage recording failed", error_type=type(error).__name__)
    finally:
        on_usage(settled_cost, started_at)
    return settled_cost


def _confirmed_hit(
    completed: TurnCompleted,
    reported: ReportedUsage,
    calls: Sequence[ProviderCall],
    expected: int,
) -> bool:
    answer = completed.message
    tokens = answer.metrics.tokens
    return (
        len(calls) == 1
        and calls[0].outcome == "completed"
        and calls[0].tokens == tokens
        and reported.settled is not None
        and reported.pending is None
        and reported.settled.tokens == tokens
        and not reported.sums_attempts
        and completed.stop_reason in {"end", "output_limit", None}
        and not (answer.meta.attempt_rewritten or answer.meta.aggregate_usage or answer.meta.fallback_model)
        and not (
            tokens.output_tokens
            or tokens.reasoning_tokens
            or tokens.audio_output_tokens
            or tokens.cache_write_tokens
            or answer.content
            or answer.reasoning_content
            or answer.redacted_reasoning_content
            or answer.tool_calls
            or (answer.provider_data or {}).get("reasoning_details")
        )
        and tokens.cache_read_tokens >= expected
    )
