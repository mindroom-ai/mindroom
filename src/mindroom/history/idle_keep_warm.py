"""Refresh a proven warm cache without generating a reply or changing its replay history."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace
from functools import partial
from math import floor
from typing import TYPE_CHECKING, TypeGuard
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.history.idle_compaction import latest_answer_window
from mindroom.history.runtime import scope_fork_from_warm_frame
from mindroom.history.summary_fork import compaction_fork_request, pin_warm_dispatch
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.prompt_cache import assess_request_prompt_cache, record_prompt_cache_refresh
from mindroom.llm.provider import ProviderCallSink, ReportedUsage, TurnCompleted, answering_identity
from mindroom.llm.usage import HelperUsage, RunMetrics
from mindroom.logging_config import get_logger
from mindroom.memory import touch_entrypoint_snapshot
from mindroom.providers.identity import session_warm_key
from mindroom.providers.pipeline.prompt_hold import resolve_pinned_prompt_hold, touch_prompt_hold
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.usage.storage import request_usage

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.config.models import ModelConfig, PromptCacheKeepWarmConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import ProviderCall

logger = get_logger(__name__)


def keep_warm_policy_eligible(policy: PromptCachePolicy | None) -> TypeGuard[PromptCachePolicy]:
    """Only bet on long fixed TTL caches."""
    return policy is not None and policy.fixed_ttl and policy.warm_ttl_seconds >= 1800.0


def keep_warm_ping_cap(config: PromptCacheKeepWarmConfig, model_config: ModelConfig | None) -> int:
    """Spend no more than half the difference between a cache write and a cache read."""
    if (pricing := model_config.pricing if model_config is not None else None) is not None:
        write, read = pricing.cache_write_price, pricing.cache_read_price
        if read > 0:
            return floor(max(0, min(config.max_pings, (write - read) / (2 * read))))
    return config.max_pings


def idle_keep_warm_window(
    updated_at: float,
    visible_runs: Sequence[AnyRunRecord],
    *,
    policy: PromptCachePolicy | None,
    now: float,
) -> tuple[float, float] | None:
    """Plan a ping near conservative expiry, provided the scope has been quiet long enough."""
    if not keep_warm_policy_eligible(policy) or (window := latest_answer_window(visible_runs)) is None:
        return None
    earliest, latest = window
    expires = earliest + policy.warm_ttl_seconds
    # All three timing bounds are at their cap for eligible TTLs (at least 30 minutes).
    fire_at = max(max(updated_at, latest) + 30, expires - 120)
    return (fire_at, expires) if fire_at < expires - 15 and now < expires else None


def cached_anchor_tokens(answer: Message) -> int:
    """Read cached input from the exact context, falling back to the billed counters."""
    counts = answer.metrics.context or answer.metrics.tokens
    return counts.cache_read_tokens + counts.cache_write_tokens


def _version(path: Path | None) -> os.stat_result | None:
    if path is not None:
        with suppress(OSError):
            return path.stat()
    return None


async def keep_warm_idle_scope(  # noqa: C901, PLR0911, PLR0915
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    *,
    runtime_paths: RuntimePaths,
    runs: Sequence[AnyRunRecord],
    answer_id: str,
    min_tokens: int,
    requester_id: str | None,
    before_request: Callable[[], None],
    can_touch: Callable[[], bool],
    clock: Callable[[], float],
    on_usage: Callable[[HelperUsage], None],
) -> bool:
    """Replay exactly the prior request's prefix and refresh local warmth only on a substantial hit."""
    if not model.capabilities.prompt_cache_prewarm or not keep_warm_policy_eligible(model.capabilities.prompt_cache):
        return False
    fork = await scope_fork_from_warm_frame(context, inputs, model=model, config=config, runs=runs, fork_only=True)
    if fork is None:
        return False
    model = fork.sizer.model
    newest = next((message for message in reversed(fork.request.messages) if message.role == "assistant"), None)
    if (
        newest is None
        or newest.id != answer_id
        or (stamp := newest.meta.request_identity) is None
        or newest.meta.fallback_model is not None
        or answering_identity(newest, model.identity) != model.identity
        or (expected_cached := cached_anchor_tokens(newest)) < min_tokens
    ):
        return False
    full = compaction_fork_request(fork.request, warm_only=True)
    full = replace(full, overrides=replace(full.overrides, wait_for_connectivity=False))
    hold_path = full.prompt_hold
    snapshot_path, snapshot_inode = full.entrypoint_snapshot or (None, None)

    def resolve() -> tuple[Sequence[Message], os.stat_result | None, os.stat_result | None]:
        hold_stat, snapshot_stat = _version(hold_path), _version(snapshot_path)
        resolved = resolve_pinned_prompt_hold(model, full)
        if not assess_request_prompt_cache(model, full, now=clock()).is_warm:
            return (), None, None
        hold_applied = bool(full.prompt_hold_pin and full.prompt_hold_pin[0] is not None)
        index = next(i for i in range(len(resolved.messages) - 1, -1, -1) if resolved.messages[i].role == "assistant")
        prefix = resolved.messages[:index] if resolved.messages[index] is newest else ()
        return (
            prefix,
            hold_stat if hold_applied else None,
            snapshot_stat if snapshot_stat is not None and snapshot_stat.st_ino == snapshot_inode else None,
        )

    prefix, hold_stat, snapshot_stat = await asyncio.to_thread(resolve)
    if not prefix or prefix[-1].role not in {"user", "tool"}:
        return False
    pinned, _ = pin_warm_dispatch(fork, full, clock)
    assert pinned is not None
    session_key = session_warm_key(
        context.storage.path.parent.parent,
        context.scope.scope_id,
        context.session_id,
        config.models[inputs.execution_plan.active_model_name],
        runtime_paths=runtime_paths,
        built_endpoint=model.identity.endpoint,
    )
    started_at = None

    async def on_send(body: Mapping[str, object]) -> None:
        nonlocal started_at
        await pinned.on_send(body)
        before_request()
        started_at = clock()

    calls: list[ProviderCall] = []
    usage_id = uuid4().hex
    request = replace(
        pinned,
        messages=prefix,
        prewarm=True,
        prompt_hold=None,
        prompt_hold_pin=None,
        on_send=on_send,
        provider_call_sink=ProviderCallSink(record=calls.append, run_id=usage_id),
    )
    completed = None
    reported = ReportedUsage()
    try:
        events = model.stream(request)
        async with (
            asyncio.timeout(inputs.execution_plan.compaction_timeout_seconds),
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
        answer = completed.message if completed is not None else None
        billed = reported.received or (answer.metrics if answer is not None else None)
        entry = request_usage(answer) if answer is not None else None
        usage = HelperUsage(
            run_id=usage_id,
            model=model.identity.id,
            provider=model.identity.provider,
            metrics=RunMetrics(tokens=billed.tokens) if billed is not None else RunMetrics(),
            requests=(entry,) if entry is not None else (),
            provider_calls=tuple(calls),
            created_at=started_at if started_at is not None else clock(),
        )
        await record_helper_usage(
            usage,
            owner=HelperUsageOwner(context.storage_factory, context.session_id),
            kind="prompt_cache_keep_warm",
            requester_id=requester_id,
        )
        on_usage(usage)
    if started_at is None or completed is None or not _confirmed_hit(completed, max(min_tokens, expected_cached)):
        logger.info("Prompt cache keep-warm stopped", reason="no_confirmed_hit")
        return False
    record_prompt_cache_refresh(
        request_identity=stamp,
        cache_route_key=model.cache_route_key,
        started_at=started_at,
        finished_at=finished_at,
        session_key=session_key,
    )
    for touch, path, stat in (
        (touch_prompt_hold, hold_path, hold_stat),
        (touch_entrypoint_snapshot, snapshot_path, snapshot_stat),
    ):
        if path is not None and stat is not None and can_touch():
            await run_blocking_until_complete(partial(touch, path, stat, now=finished_at))
    return True


def _confirmed_hit(completed: TurnCompleted, threshold: int) -> bool:
    answer = completed.message
    tokens = answer.metrics.tokens
    return (
        completed.stop_reason in {"end", "output_limit", None}
        and not (answer.meta.attempt_rewritten or answer.meta.aggregate_usage or answer.meta.fallback_model)
        and not (
            tokens.output_tokens
            or tokens.reasoning_tokens
            or answer.content
            or answer.reasoning_content
            or answer.tool_calls
        )
        and tokens.cache_read_tokens >= max(1, threshold // 2)
        and tokens.cache_write_tokens <= tokens.cache_read_tokens
    )
