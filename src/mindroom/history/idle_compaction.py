"""Cache- and spend-aware policy for compacting an idle conversation's stored history."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from functools import partial
from itertools import takewhile
from typing import TYPE_CHECKING

from mindroom.constants import AI_RUN_METADATA_KEY, PROMPT_CACHE_IDLE_SECONDS
from mindroom.history.compaction import compact_scope_history, scope_usage_recorder
from mindroom.history.native import configure_native_history, native_history_route, with_native_history
from mindroom.history.replay import (
    estimate_summary_text_tokens,
    estimate_summary_tokens,
    prompt_visible_history,
    scope_visible_runs,
)
from mindroom.history.request_messages import request_layout
from mindroom.history.runtime import extract_last_static_tokens, scope_fork_from_warm_frame, summary_cap_for_runs
from mindroom.history.storage import read_scope_state
from mindroom.history.summarizer import load_summarizer
from mindroom.history.tool_pruning import (
    PRUNED_TOOL_OUTPUT_VERSION,
    can_prune_tool_outputs,
    select_cold_turn_prune_ids,
    tier1_min_headroom,
)
from mindroom.history.types import owner_scope
from mindroom.llm.prompt_cache import assess_idle_prompt_cache, prompt_activity_window
from mindroom.llm.provider import ModelRequest, answering_identity
from mindroom.model_usage import message_context_tokens
from mindroom.native_compaction import native_checkpoint_id, native_replay
from mindroom.providers.identity import model_identity
from mindroom.providers.prompt_cache_policy import configured_prompt_cache_policy

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import IdleCompactionConfig, ModelConfig
    from mindroom.constants import RuntimePaths
    from mindroom.history.compaction import CompactionCommitGuard
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import CompactionOutcome, HistoryPreparationInputs, ResolvedHistoryExecutionPlan
    from mindroom.llm.messages import Message
    from mindroom.llm.prompt_cache import PromptCachePolicy, PromptCacheState
    from mindroom.llm.provider import ModelIdentity, ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.types import ConversationSession


_PLAIN_ANSWER_FRAMING_BOUND = 128


@dataclass(frozen=True, slots=True)
class IdleCandidateDecision:
    """Whether a loaded conversation warrants a provider summary call, and the budgets used to decide."""

    qualifies: bool
    reason: str
    idle_threshold_tokens: int | None = None
    effective_context_tokens: int | None = None
    history_tokens: int | None = None
    uncompacted_tokens: int | None = None
    max_summary_tokens: int | None = None
    cache_is_warm: bool = False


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


def latest_assistant_touch(visible_runs: Sequence[AnyRunRecord]) -> float | None:
    """Return the newest possible cache touch from an assistant response."""
    return max(
        (
            window[1]
            for run in visible_runs
            for message in run.messages
            if message.role == "assistant" and not message.from_history and (window := prompt_activity_window(message))
        ),
        default=None,
    )


def assess_conversation_quietness(
    updated_at: int,
    visible_runs: Sequence[AnyRunRecord],
    *,
    policy: PromptCachePolicy | None,
    idle_seconds_override: int | None,
    now: float,
) -> tuple[bool, PromptCacheState]:
    """Use the latest storage or assistant activity for quietness, keeping cache warmth distinct on cached routes."""
    touched = max(float(updated_at), latest_assistant_touch(visible_runs) or 0.0)
    cache = assess_idle_prompt_cache(policy, last_touched_at=touched, now=now)
    if idle_seconds_override is None and policy is not None:
        return cache.is_cold, cache
    return now - touched >= (idle_seconds_override or PROMPT_CACHE_IDLE_SECONDS), cache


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
    wire_bound = len(json.dumps(text, ensure_ascii=True)) + _PLAIN_ANSWER_FRAMING_BOUND
    tail_bound = max(wire_bound, counts.output_tokens) + counts.reasoning_tokens
    return reported + tail_bound < idle_threshold


async def evaluate_idle_candidate(
    *,
    session: ConversationSession,
    visible_runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    model_config: ModelConfig | None,
    idle_threshold: int,
    cache_state: PromptCacheState,
) -> IdleCandidateDecision:
    """Size an eligible, nonempty snapshot off the event loop and check its expected gain."""
    return await asyncio.to_thread(
        _size_candidate,
        session,
        visible_runs,
        inputs,
        model,
        model_config.provider if model_config is not None else None,
        idle_threshold,
        cache_state,
    )


def _estimated_context_from_usage(
    run: AnyRunRecord,
    model: ModelProvider,
    configured_provider: str | None,
    request: ModelRequest,
    history_tokens: int,
) -> int | None:
    if (anchor := _latest_usage_anchor(run, model.identity, configured_provider)) is None:
        return None
    answer, reported = anchor
    route = request.native_compaction.route if request.native_compaction is not None else None
    boundary = native_replay(request.messages, route, reset_scope=model.capabilities.replay_reset_scope).boundary
    for index in range(len(request.messages) - 1, boundary, -1):
        if request.messages[index].id == answer.id:
            # As in RequestSizer, usage measures the input, not the answer and any later replayed messages.
            tail = model.request_tokens(request, start=index) if index else history_tokens
            return reported + tail
    return None


def _static_overhead(run: AnyRunRecord, model: ModelProvider, empty_tokens: int) -> int:
    # The preflight count's non-history part includes the turn it answered. That turn is now part of history.
    static = extract_last_static_tokens((run,), model.identity)
    if not static:
        return 0
    prefix = takewhile(lambda message: message.role in {"system", "user"}, run.messages)
    inputs = tuple(message for message in prefix if message.role == "user" and not message.from_history)
    return max(0, static - (model.request_tokens(ModelRequest(messages=inputs)) - empty_tokens))


def _size_candidate(
    session: ConversationSession,
    runs: Sequence[AnyRunRecord],
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    configured_provider: str | None,
    threshold: int,
    cache_state: PromptCacheState,
) -> IdleCandidateDecision:
    settings, plan = inputs.history_settings, inputs.execution_plan
    limit, identity = plan.limit_tokens, model.identity
    replay = partial(prompt_visible_history, session, settings)
    layout = partial(request_layout, summary=session.summary)
    empty_tokens = model.request_tokens(ModelRequest(messages=()))
    static_tokens = _static_overhead(runs[-1], model, empty_tokens)
    native = configure_native_history(
        model,
        plan=plan,
        history_settings=settings,
        session=session,
        allowed=True,
        runs=runs,
        static_tokens=static_tokens,
    )
    request = with_native_history(ModelRequest(messages=layout(history=replay())), native)
    history = model.request_tokens(request) - empty_tokens
    uncompacted = max(0, history - estimate_summary_tokens(session, model))
    # Reported input can count turns or tool calls that bounded replay has since dropped.
    effective = (
        _estimated_context_from_usage(runs[-1], model, configured_provider, request, history)
        if settings.replays_whole_history
        else None
    )
    if effective is None:
        # A saved pre-flight estimate may predate the entire tool loop; reuse only its non-history share.
        effective = static_tokens + history
    cap = summary_cap_for_runs(runs, limit, identity) if limit is not None else None
    min_gain = tier1_min_headroom(threshold)
    has_cache = model.capabilities.prompt_cache is not None
    reason = "qualifies"
    if effective < threshold:
        reason = "below_threshold"
    elif uncompacted < min_gain:
        reason = "below_min_gain"
    elif cap is not None and (cap == 0 or estimate_summary_text_tokens("", model, upper_bound=True) > cap):
        reason = "no_summary_budget"
    elif (
        has_cache
        and cache_state.is_cold
        and settings.replays_whole_history
        and can_prune_tool_outputs(model, request, session.runs, allowed=True)
    ):
        pruned = read_scope_state(session).pruned_tool_output_map()
        if native_history_route(native) is None and (ids := select_cold_turn_prune_ids(runs, already_pruned=pruned)):
            marks = {**dict.fromkeys(ids, PRUNED_TOOL_OUTPUT_VERSION), **pruned}
            projected = replace(request, messages=layout(history=replay(pruned_tool_outputs=marks)))
            projected_tokens = model.request_tokens(projected) - empty_tokens
            savings = max(0, history - projected_tokens)
            effective, uncompacted = max(0, effective - savings), max(0, uncompacted - savings)
            if effective < threshold:
                reason = "cold_pruning_sufficient"
            elif uncompacted < min_gain:
                reason = "below_min_gain"
    return IdleCandidateDecision(
        qualifies=reason == "qualifies",
        reason=reason,
        idle_threshold_tokens=threshold,
        effective_context_tokens=effective,
        history_tokens=history,
        uncompacted_tokens=uncompacted,
        max_summary_tokens=cap,
        cache_is_warm=has_cache and cache_state.is_warm,
    )


async def _identity_complete(outcome: CompactionOutcome) -> CompactionOutcome:
    return outcome


async def compact_idle_scope(
    *,
    context: ScopeSessionContext,
    inputs: HistoryPreparationInputs,
    model: ModelProvider,
    config: Config,
    runtime_paths: RuntimePaths,
    decision: IdleCandidateDecision,
    guard_commit: CompactionCommitGuard,
    before_request: Callable[[], None] | None = None,
) -> CompactionOutcome | None:
    """Compact the sized snapshot, letting ``before_request`` veto each fork or XML summary attempt by raising."""
    storage, session, plan = context.storage, context.session, inputs.execution_plan
    if session is None or not decision.qualifies:
        return None
    summarizer = await asyncio.to_thread(
        load_summarizer,
        plan,
        inputs.history_settings,
        config=config,
        runtime_paths=runtime_paths,
        session_id=session.session_id,
        scope=owner_scope(session),
        on_usage=scope_usage_recorder(storage, session.session_id),
    )
    fork = None
    if decision.cache_is_warm:
        fork = await scope_fork_from_warm_frame(
            context,
            plan,
            model=model,
            config=config,
            runs=scope_visible_runs(session),
        )
    return await compact_scope_history(
        storage=storage,
        session=session,
        mode="auto",
        kind="idle",
        summarizer=replace(summarizer, before_request=before_request),
        available_history_budget=decision.max_summary_tokens,
        max_summary_tokens=decision.max_summary_tokens,
        before_tokens=decision.history_tokens or 0,
        replay_window_tokens=plan.replay_window_tokens,
        threshold_tokens=decision.idle_threshold_tokens,
        progress=None,
        complete=_identity_complete,
        model=model,
        fork=fork,
        require_unmodified_tail=True,
        guard_commit=guard_commit,
    )
