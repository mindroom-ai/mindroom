"""Cache- and spend-aware policy for compacting an idle conversation's stored history."""

from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING

from mindroom.constants import AI_RUN_METADATA_KEY
from mindroom.history.compaction import compact_scope_history, scope_usage_recorder
from mindroom.history.replay import estimate_prompt_visible_history_tokens, estimate_summary_tokens, scope_visible_runs
from mindroom.history.runtime import scope_fork_from_warm_frame, summary_cap_for_runs
from mindroom.history.storage import read_scope_state
from mindroom.history.summarizer import Summarizer, SummaryModel
from mindroom.history.tool_pruning import tier1_min_headroom
from mindroom.history.types import owner_scope
from mindroom.llm.prompt_cache import prompt_activity_window
from mindroom.llm.provider import answering_identity
from mindroom.llm.runs import RunStatus
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import native_checkpoint_id
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import IdleCompactionConfig, ModelConfig
    from mindroom.history.compaction import CompactionCommitGuard
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.summary_fork import SummaryFork
    from mindroom.history.types import CompactionOutcome, HistoryPreparationInputs, ResolvedHistoryExecutionPlan
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession


_PLAIN_ANSWER_WRAPPER_BYTES = 128  # Heuristic allowance for the serialized reply envelope.


def idle_session_blocked(session: ConversationSession) -> bool:
    """Keep idle compaction out of persisted forced-compaction and paused approval work."""
    return read_scope_state(session).force_compact_before_next_run or any(
        run.status is RunStatus.paused for run in session.runs
    )


def resolve_idle_compaction_threshold(
    plan: ResolvedHistoryExecutionPlan,
    idle_config: IdleCompactionConfig,
) -> int | None:
    """Resolve the idle threshold without exceeding the foreground trigger or usable replay budget."""
    window, trigger, limit = plan.replay_window_tokens, plan.trigger_tokens, plan.limit_tokens
    if window is None or trigger is None or limit is None:
        return None
    threshold = idle_config.threshold_tokens
    if threshold is None:
        percent = idle_config.threshold_percent
        threshold = trigger // 2 if percent is None else int(window * percent)
    return min(threshold, trigger, limit)


def resolve_idle_prompt_cache_policy(config: Config, model_name: str) -> PromptCachePolicy | None:
    """Get the route's actual configured cache bounds without opening a provider."""
    model_config = config.models.get(model_name)
    return configured_prompt_cache_policy(model_config) if model_config is not None else None


def idle_compaction_window(
    updated_at: float,
    visible_runs: Sequence[AnyRunRecord],
    *,
    policy: PromptCachePolicy | None,
    idle_seconds_override: int | None,
    now: float,
) -> tuple[float, float] | None:
    """Return the planned fire time and conservative cache expiry, if there is room for a warm attempt."""
    if policy is None:
        return None
    answer = next(
        (
            message
            for run in reversed(visible_runs)
            for message in reversed(run.messages)
            if message.role == "assistant" and not message.from_history
        ),
        None,
    )
    if answer is None or (window := prompt_activity_window(answer)) is None:
        return None
    earliest, latest = window
    ttl = policy.warm_ttl_seconds
    quiet_since = max(float(updated_at), latest)
    expires = earliest + ttl
    lead = min(300, ttl * 0.15)
    min_quiet = min(30, ttl * 0.2)
    headroom = min(15, ttl * 0.1)
    fire_at = (
        quiet_since + idle_seconds_override
        if idle_seconds_override is not None
        else max(quiet_since + min_quiet, expires - lead)
    )
    if fire_at >= expires - headroom or now >= expires:
        return None
    return fire_at, expires


def _latest_usage_anchor(
    run: AnyRunRecord,
    identity: ModelIdentity,
    configured_provider: str | None,
) -> tuple[Message, int] | None:
    if (run.model, run.model_provider) != (identity.id, identity.provider):
        return None
    # A reply that omitted history cannot anchor a whole-history replay.
    match (run.metadata or {}).get(AI_RUN_METADATA_KEY):
        case {"compaction": {"replay_plan": {"mode": "limited" | "disabled"}}}:
            return None
    last = next((msg for msg in reversed(run.messages) if msg.role == "assistant" and not msg.from_history), None)
    if last is None or answering_identity(last, identity) != identity:
        return None
    reported = message_context_tokens(
        last,
        provider=identity.provider,
        configured_provider=configured_provider,
        model_id=identity.id,
    )
    return (last, reported.tokens) if reported is not None else None


def fast_below_idle_threshold(
    visible_runs: Sequence[AnyRunRecord],
    *,
    model_config: ModelConfig | None,
    idle_threshold: int,
) -> bool:
    """Reject a whole-history scope when usage plus a cheap replay suffix bound stays below the threshold."""
    if not visible_runs or model_config is None:
        return False
    run = visible_runs[-1]
    anchor = _latest_usage_anchor(run, model_identity(model_config), model_config.provider)
    if anchor is None:
        return False
    answer, reported = anchor
    text = answer.content
    if answer is not run.messages[-1] or not isinstance(text, str) or len(text) >= idle_threshold - reported:
        return False
    if any(
        (
            answer.compressed_content,
            answer.name,
            answer.tool_calls,
            answer.reasoning_content,
            answer.redacted_reasoning_content,
            answer.provider_data,
            answer.images,
            answer.audio,
            answer.videos,
            answer.files,
            native_checkpoint_id(answer),
        ),
    ):
        return False
    # An ASCII JSON string bounds even escaped text on byte-level tokenizers. Allow room for the wire's wrapper.
    counts = answer.metrics.tokens
    wire_bound = len(json.dumps(text, ensure_ascii=True)) + _PLAIN_ANSWER_WRAPPER_BYTES
    tail_bound = max(wire_bound, counts.output_tokens) + counts.reasoning_tokens
    return reported + tail_bound < idle_threshold


def _idle_replay_budget(
    fork: SummaryFork,
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
    threshold: int,
    *,
    now: float,
) -> tuple[int, int] | None:
    size = fork.sizer.size(fork.request, now=now)
    if not size.cache.is_warm or size.tokens < threshold:
        return None
    model = fork.sizer.model
    before = estimate_prompt_visible_history_tokens(
        session=session,
        history_settings=inputs.history_settings,
        model=model,
    )
    if before - estimate_summary_tokens(session, model) < tier1_min_headroom(threshold):
        return None
    limit = inputs.execution_plan.limit_tokens
    cap = before - 1
    if limit is not None:
        cap = min(cap, summary_cap_for_runs(runs, limit, model.identity))
    return before, cap


async def _identity_complete(outcome: CompactionOutcome) -> CompactionOutcome:
    return outcome


async def compact_idle_scope(
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    *,
    idle_threshold: int,
    guard_commit: CompactionCommitGuard,
    before_request: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.time,
) -> CompactionOutcome | None:
    """Compact one eligible snapshot through the warm conversation model, never an XML summary provider."""
    storage, session, plan = context.storage, context.session, inputs.execution_plan
    if session is None or idle_session_blocked(session) or not (runs := scope_visible_runs(session)):
        return None
    fork = await scope_fork_from_warm_frame(context, plan, model=model, config=config, runs=runs, fork_only=True)
    if fork is None:
        return None
    budget = await asyncio.to_thread(_idle_replay_budget, fork, session, runs, inputs, idle_threshold, now=clock())
    if budget is None:
        return None
    before, cap = budget
    summarizer = Summarizer(
        model=SummaryModel(fork.sizer.model, plan.active_model_name, fork.input_limit_tokens),
        fallback=None,
        prompt=config.get_prompt("COMPACTION_SUMMARY_PROMPT"),
        timeout_seconds=plan.compaction_timeout_seconds,
        history_settings=inputs.history_settings,
        session_id=session.session_id,
        scope=owner_scope(session),
        on_usage=scope_usage_recorder(storage, session.session_id),
        before_request=before_request,
        clock=clock,
    )
    return await compact_scope_history(
        storage=storage,
        session=session,
        mode="auto",
        kind="idle",
        summarizer=summarizer,
        available_history_budget=cap,
        max_summary_tokens=cap,
        before_tokens=before,
        replay_window_tokens=plan.replay_window_tokens,
        threshold_tokens=idle_threshold,
        progress=None,
        complete=_identity_complete,
        model=fork.sizer.model,
        fork=fork,
        fork_only=True,
        require_unmodified_tail=True,
        guard_commit=guard_commit,
    )
