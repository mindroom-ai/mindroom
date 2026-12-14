"""Refresh a proven warm cache without generating a reply or changing its replay history."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import replace
from functools import partial
from math import floor
from typing import TYPE_CHECKING, NamedTuple, TypeGuard
from uuid import uuid4

from mindroom.background_tasks import run_blocking_until_complete
from mindroom.budgets.pricing import model_prices
from mindroom.file_locks import touch_file_version
from mindroom.helper_usage import HelperUsageOwner, record_helper_usage
from mindroom.history import idle_compaction
from mindroom.history.runtime import scope_prewarm_request
from mindroom.history.summary_fork import compaction_fork_request, pin_warm_answer_dispatch
from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.message_meta import ModelProvenance
from mindroom.llm.prompt_cache import assess_request_prompt_cache, record_prompt_cache_refresh
from mindroom.llm.provider import ProviderCallSink, ReportedUsage, TurnCompleted, answering_identity
from mindroom.llm.usage import HelperUsage, RequestUsage, RunMetrics
from mindroom.logging_config import get_logger
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import recorded_native_settings
from mindroom.providers.identity import model_identity, session_warm_key
from mindroom.providers.pipeline.prompt_hold import resolve_pinned_prompt_hold
from mindroom.tool_system.context_bound_streams import closing_async_stream

if TYPE_CHECKING:
    import os
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.config.models import IdleCompactionConfig, ModelConfig, PromptCacheKeepWarmConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import HistoryPreparationInputs
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import ProviderCall

__all__ = ["idle_keep_warm_window", "idle_work_settings", "keep_warm_idle_scope"]

logger = get_logger(__name__)


def _keep_warm_policy_eligible(policy: PromptCachePolicy | None) -> TypeGuard[PromptCachePolicy]:
    """Only bet on long fixed TTL caches."""
    return policy is not None and policy.fixed_ttl and policy.warm_ttl_seconds >= 1800.0


def idle_keep_warm_window(
    updated_at: float,
    visible_runs: Sequence[AnyRunRecord],
    *,
    policy: PromptCachePolicy | None,
    now: float,
) -> tuple[float, float] | None:
    """Plan a ping near conservative expiry, provided the scope has been quiet long enough."""
    if not _keep_warm_policy_eligible(policy) or (window := idle_compaction.latest_answer_window(visible_runs)) is None:
        return None
    earliest, latest = window
    expires = earliest + policy.warm_ttl_seconds
    # All three timing bounds are at their cap for eligible TTLs (at least 30 minutes).
    fire_at = max(max(updated_at, latest) + 30, expires - 120)
    return (fire_at, expires) if fire_at < expires - 15 and now < expires else None


class _IdleWorkPlan(NamedTuple):
    """Idle compaction precedes a cache ping even when its configured delay is longer."""

    compaction: tuple[float, float] | None
    keep_warm: tuple[float, float] | None

    def deadline(self, now: float, *, compaction_checked: bool = False) -> tuple[float, float] | None:
        """Return the next viable window, or stop when neither phase can run warm."""
        window = (None if compaction_checked else self.compaction) or self.keep_warm
        return window if window is not None and now < window[1] else None

    def compaction_threshold(
        self,
        inputs: HistoryPreparationInputs,
        idle: IdleCompactionConfig | None,
        runs: Sequence[AnyRunRecord],
        model_config: ModelConfig | None,
    ) -> int | None:
        """Return the threshold only when due compaction can benefit from opening a fork."""
        if self.compaction is None or idle is None or not runs:
            return None
        threshold = idle_compaction.resolve_idle_compaction_threshold(inputs.execution_plan, idle)
        return (
            None
            if threshold is not None
            and idle_compaction.fast_below_idle_threshold(
                runs,
                model_config=model_config,
                idle_threshold=threshold,
            )
            else threshold
        )


class _IdleWorkSettings(NamedTuple):
    """Applicable compaction and keep-warm limits before opening the conversation store."""

    idle: IdleCompactionConfig | None
    policy: PromptCachePolicy | None
    min_tokens: int
    max_pings: int

    @property
    def enabled(self) -> bool:
        """Whether either kind of idle work can run on this route."""
        return self.idle is not None or self.max_pings > 0

    def ping_cap(self, answer: Message, config: Config, model_config: ModelConfig | None) -> int:
        """Spend no more than half the difference between a cache write and a cache read."""
        if model_config is None or not self.max_pings:
            return self.max_pings
        identity = model_identity(model_config)
        priced = model_prices(config).get((identity.provider, identity.id))
        if priced is None:
            return self.max_pings
        stamp = answer.meta.model
        context = message_context_tokens(
            answer,
            provider=stamp.provider if isinstance(stamp, ModelProvenance) else None,
            configured_provider=model_config.provider,
            model_id=model_config.id,
        )
        rates = priced.pricing.rates_for_input_tokens(context.tokens if context is not None else 0)
        read, write = rates.cache_read_price, rates.cache_write_price
        if write <= read:
            return 0
        return floor(min(self.max_pings, (write - read) / (2 * read))) if read > 0 else self.max_pings

    def deadlines(
        self,
        updated_at: float,
        runs: Sequence[AnyRunRecord],
        answer: Message,
        pings_sent: int | None,
        ping_cap: int,
        now: float,
    ) -> _IdleWorkPlan:
        """Compute both deadlines from the same stored answer and cache lifetime."""
        idle, policy, min_tokens, _ = self
        return _IdleWorkPlan(
            idle_compaction.idle_compaction_window(
                updated_at,
                runs,
                policy=policy,
                idle_seconds_override=idle.idle_seconds,
                now=now,
            )
            if idle is not None
            else None,
            idle_keep_warm_window(updated_at, runs, policy=policy, now=now)
            if pings_sent is not None and pings_sent < ping_cap and _cached_anchor_tokens(answer) >= min_tokens
            else None,
        )


def idle_work_settings(
    config: Config,
    model_name: str,
    *,
    idle: IdleCompactionConfig | None,
    keep_warm: PromptCacheKeepWarmConfig,
    threaded: bool,
) -> _IdleWorkSettings:
    """Resolve both idle policies without loading stored history."""
    policy = idle_compaction.resolve_idle_prompt_cache_policy(config, model_name)
    if idle is not None and not idle_compaction.idle_policy_eligible(policy, idle.idle_seconds):
        idle = None
    cap = keep_warm.max_pings if threaded and keep_warm.enabled and _keep_warm_policy_eligible(policy) else 0
    return _IdleWorkSettings(idle, policy, keep_warm.min_tokens, cap)


def _cached_anchor_tokens(answer: Message) -> int:
    """Read cached input from the exact context, falling back to the billed counters."""
    counts = answer.metrics.context or answer.metrics.tokens
    return counts.cache_read_tokens + counts.cache_write_tokens


def _version(path: Path | None) -> os.stat_result | None:
    if path is not None:
        with suppress(OSError):
            return path.stat()
    return None


async def keep_warm_idle_scope(  # noqa: C901, PLR0911, PLR0912, PLR0915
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
    if not model.capabilities.prompt_cache_prewarm or not _keep_warm_policy_eligible(model.capabilities.prompt_cache):
        return False
    base = await scope_prewarm_request(context, runs)
    if base is None:
        return False
    newest = next((message for message in reversed(base.messages) if message.role == "assistant"), None)
    if (
        newest is None
        or newest.id != answer_id
        or (stamp := newest.meta.request_identity) is None
        or newest.meta.aggregate_usage
        or newest.meta.fallback_model is not None
        or answering_identity(newest, model.identity) != model.identity
        or (expected_cached := _cached_anchor_tokens(newest)) < min_tokens
    ):
        return False
    # Wire identity can ignore a managed trigger threshold; retain the policy the answer actually saw.
    native = base.native_compaction
    recorded = recorded_native_settings(newest)
    if (replace(native, basis=None) if native is not None else None) != (
        replace(recorded, basis=None) if recorded is not None else None
    ):
        return False
    full = compaction_fork_request(base, warm_only=True)
    full = replace(full, overrides=replace(full.overrides, wait_for_connectivity=False))
    hold_path = full.prompt_hold
    snapshot_path, snapshot_inode = full.entrypoint_snapshot or (None, None)

    def resolve() -> tuple[Sequence[Message], os.stat_result | None, os.stat_result | None]:
        hold_stat, snapshot_stat = _version(hold_path), _version(snapshot_path)
        resolved = resolve_pinned_prompt_hold(model, full)
        if not assess_request_prompt_cache(model, full, now=clock()).is_warm:
            return (), None, None
        hold_applied = bool(full.prompt_hold_pin and full.prompt_hold_pin[0] is not None)
        index = next(
            (i for i in range(len(resolved.messages) - 1, -1, -1) if resolved.messages[i].role == "assistant"),
            -1,
        )
        prefix = resolved.messages[:index] if index >= 0 and resolved.messages[index] is newest else ()
        return (
            prefix,
            hold_stat if hold_applied else None,
            snapshot_stat if snapshot_stat is not None and snapshot_stat.st_ino == snapshot_inode else None,
        )

    prefix, hold_stat, snapshot_stat = await asyncio.to_thread(resolve)
    if not prefix or prefix[-1].role not in {"user", "tool"}:
        return False
    pinned, _ = pin_warm_answer_dispatch(model, newest, full, clock)
    if pinned is None:
        return False
    session_key = await asyncio.to_thread(
        session_warm_key,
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
    timeout = min(inputs.execution_plan.compaction_timeout_seconds, idle_compaction.IDLE_PROVIDER_MAX_TIMEOUT_SECONDS)
    try:
        events = model.stream(request)
        async with asyncio.timeout(timeout), closing_async_stream(events):
            async for event in events:
                reported.observe(event)
                if isinstance(event, TurnCompleted):
                    completed = event
        finished_at = clock()
    except (ProviderError, WarmCacheUnavailableError, TimeoutError) as error:
        logger.info("Prompt cache keep-warm stopped", reason=type(error).__name__)
        return False
    finally:
        if calls:
            await _record_ping_usage(
                context,
                completed,
                reported,
                calls,
                identity=model.identity,
                usage_id=usage_id,
                requester_id=requester_id,
                started_at=started_at if started_at is not None else clock(),
                on_usage=on_usage,
            )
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
    for path, stat in ((hold_path, hold_stat), (snapshot_path, snapshot_stat)):
        if path is not None and stat is not None and can_touch():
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
    on_usage: Callable[[HelperUsage], None],
) -> None:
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
        on_usage(usage)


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
            or (answer.provider_data or {}).get("reasoning_details")
            or answer.tool_calls
        )
        and tokens.cache_read_tokens >= max(1, threshold // 2)
        and tokens.cache_write_tokens <= tokens.cache_read_tokens
    )
