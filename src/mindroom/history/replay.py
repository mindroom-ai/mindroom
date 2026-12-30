"""Materialize, verify, and fit persisted history replay."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mindroom.history.request_messages import request_layout, scope_history_messages
from mindroom.history.run_visibility import replays_in_scope
from mindroom.history.summary_message import compaction_summary_message, compaction_summary_text, is_scope_summary
from mindroom.history.tool_pruning import checkpoint_limit_before_pruned_outputs
from mindroom.history.types import (
    NO_STORED_HISTORY,
    HistoryPolicy,
    HistoryScope,
    ResolvedHistorySettings,
    ResolvedReplayPlan,
    history_scope_state_from_metadata,
    owner_scope,
    replayed_summary_text,
)
from mindroom.llm.provider import ModelRequest
from mindroom.llm.request_identity import message_digest
from mindroom.logging_config import get_logger
from mindroom.native_compaction import native_checkpoint_id
from mindroom.token_counting.counts import count

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.session_storage.summary_rows import FoldBasis
    from mindroom.session_storage.types import ConversationSession

__all__ = [
    "HistorySummaryBudgetError",
    "compaction_marker",
    "configured_replay_plan",
    "current_summary_text",
    "estimate_prompt_visible_history_tokens",
    "estimate_summary_text_tokens",
    "estimate_summary_tokens",
    "estimate_summary_wrapper_tokens",
    "estimate_whole_history_tokens",
    "fold_replay_facts",
    "has_effective_persisted_replay",
    "log_replay_plan",
    "plan_replay_that_fits",
    "prompt_visible_history",
    "scope_visible_runs",
]

logger = get_logger(__name__)


class HistorySummaryBudgetError(RuntimeError):
    """The saved summary cannot fit in the current run's history budget."""

    def __init__(self, *, summary_tokens: int, available_tokens: int) -> None:
        super().__init__(
            "Saved conversation summary exceeds the available history budget "
            f"({summary_tokens} estimated tokens; {available_tokens} available). "
            "Choose a model with a larger context window or reduce the current prompt.",
        )


def estimate_prompt_visible_history_tokens(
    *,
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
    model: ModelProvider,
    max_messages: int | None = None,
) -> int:
    """Estimate the durable summary plus visible persisted history of the scope owning ``session`` for one run.

    The history is the selection a request under ``history_settings`` sends, estimated as ``model``'s route renders
    it, optionally capped to the newest ``max_messages`` conversation messages.
    """
    history = prompt_visible_history(session, history_settings, max_messages=max_messages)
    return _added_tokens(model, request_layout(summary=session.summary, history=history))


def estimate_whole_history_tokens(
    summary: str | None,
    runs: Sequence[AnyRunRecord],
    *,
    scope: HistoryScope,
    model: ModelProvider,
    pruned_tool_outputs: Mapping[str, int],
) -> int:
    """Size the whole portable history projection under the same pruning map before and after a checkpoint."""
    history = scope_history_messages(runs, scope=scope, pruned_tool_outputs=pruned_tool_outputs)
    return _added_tokens(model, request_layout(summary=summary, history=history))


def _added_tokens(model: ModelProvider, messages: Sequence[Message]) -> int:
    """Return what ``messages`` add to a request ``model`` receives, without what its route sends beside any messages.

    A route can send instructions of its own with every request, which the request without its history already counts.
    """
    with_messages = model.request_tokens(ModelRequest(messages=tuple(messages)))
    return with_messages - model.request_tokens(ModelRequest(messages=()))


def prompt_visible_history(
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
    *,
    pruned_tool_outputs: Mapping[str, int] | None = None,
    max_messages: int | None = None,
) -> list[Message]:
    """Return the stored history a request under ``history_settings`` replays for the scope owning ``session``."""
    policy = history_settings.policy
    num_history_messages = policy.num_history_messages
    if max_messages is not None:
        num_history_messages = max_messages if num_history_messages is None else min(num_history_messages, max_messages)
    if pruned_tool_outputs is None:
        pruned_tool_outputs = history_scope_state_from_metadata(session.metadata).pruned_tool_output_map()
    return scope_history_messages(
        session.runs,
        scope=owner_scope(session),
        num_history_runs=policy.num_history_runs,
        num_history_messages=num_history_messages,
        max_tool_calls_from_history=history_settings.max_tool_calls_from_history,
        pruned_tool_outputs=pruned_tool_outputs,
    )


def estimate_summary_tokens(session: ConversationSession, model: ModelProvider) -> int:
    """Estimate the tokens the scope's summary message adds to a request ``model`` receives."""
    summary = current_summary_text(session)
    if summary is None:
        return 0
    return estimate_summary_text_tokens(summary, model)


def estimate_summary_text_tokens(summary: str, model: ModelProvider, *, upper_bound: bool = False) -> int:
    """Estimate the tokens the summary message holding ``summary`` adds to a request ``model`` receives.

    The route's size of that message, never below its text's count. ``upper_bound`` keeps the count from undercounting
    while the vocabulary loads, as a check before storing a summary, which every later reply replays, needs.
    """
    message = compaction_summary_message(summary, run_local=False)
    tokens = count(model.token_counter, str(message.content), upper_bound=upper_bound)
    return max(tokens, _added_tokens(model, (message,)))


def estimate_summary_wrapper_tokens(model: ModelProvider) -> int | None:
    """Return the empty replay message's size when its text counter is available."""
    wrapper = compaction_summary_message("", run_local=False)
    if model.token_counter.estimate(str(wrapper.content)) is None:
        return None
    return estimate_summary_text_tokens("", model, upper_bound=True)


def scope_visible_runs(session: ConversationSession) -> list[AnyRunRecord]:
    """Return the model-history-visible runs of the scope owning ``session``, in stored order."""
    scope = owner_scope(session)
    return [run for run in session.runs if replays_in_scope(run, scope)]


def current_summary_text(session: ConversationSession) -> str | None:
    """Return the session's durable summary as replay reads it (``replayed_summary_text``), or None without one."""
    return replayed_summary_text(session.summary.text) if session.summary is not None else None


def _holds_fold_basis(
    history: Sequence[Message],
    *,
    basis_summary: str | None,
    basis_runs: Sequence[AnyRunRecord],
    scope: HistoryScope,
    pruned_tool_outputs: Mapping[str, int] | None = None,
) -> bool:
    """Return whether the scope summary text and ordered run messages match the fold's stored basis."""
    scope_summaries = [message for message in history if is_scope_summary(message)]
    expected_summary = replayed_summary_text(basis_summary)
    if len(scope_summaries) > 1 or bool(scope_summaries) != (expected_summary is not None):
        return False
    if scope_summaries:
        try:
            rendered = replayed_summary_text(compaction_summary_text(scope_summaries[0]))
        except ValueError:
            return False
        if rendered != expected_summary:
            return False

    non_summary = [message for message in history if not is_scope_summary(message)]
    expected = scope_history_messages(basis_runs, scope=scope, pruned_tool_outputs=pruned_tool_outputs)
    return len(non_summary) == len(expected) and all(
        (digest := message_digest(actual)) is not None and digest == message_digest(target)
        for actual, target in zip(non_summary, expected, strict=True)
    )


def fold_replay_facts(
    basis: FoldBasis,
    history: Sequence[Message],
    *,
    scope: HistoryScope,
    settings: ResolvedHistorySettings,
    plan: ResolvedReplayPlan | None,
    model: ModelProvider,
    request: ModelRequest,
    checkpoint_enabled: bool,
    has_fallback: bool,
) -> tuple[bool, int]:
    """Return whether live history matches the fold basis and how many runs may be checkpointed."""
    matches = _holds_fold_basis(
        history,
        basis_summary=basis.summary,
        basis_runs=basis.runs,
        scope=scope,
        pruned_tool_outputs=basis.pruned_tool_outputs,
    )
    native_route = model.native_history_route
    # Approval replay can move a finite window or be bound to the original request prefix.
    if (
        not matches
        or not checkpoint_enabled
        or not settings.replays_whole_history
        or plan is None
        or not plan.replays_whole_history
        or basis.has_paused_run
        or request.native_compaction is not None
        or any(native_checkpoint_id(message) is not None for message in request.messages)
        or (native_route is not None and not request.portable_replay)
        # A stage hiding the route can also rebuild the request without its portable replay flag.
        or (native_route is None and model.capabilities.explicitly_stored_continuation)
        or model.capabilities.may_bind_prefix
        or has_fallback
    ):
        return matches, 0
    return matches, checkpoint_limit_before_pruned_outputs(basis.runs, history, basis.pruned_tool_outputs)


def compaction_marker(session: ConversationSession) -> tuple[str | None, str | None]:
    """Identify what ``session``'s replayed history was last compacted into: its summary and newest native checkpoint.

    A changed marker means a compaction rewrote the history that requests replay.
    """
    checkpoint = next(
        (
            checkpoint_id
            for run in reversed(scope_visible_runs(session))
            for message in reversed(run.messages)
            if (checkpoint_id := native_checkpoint_id(message)) is not None
        ),
        None,
    )
    return current_summary_text(session), checkpoint


def plan_replay_that_fits(
    *,
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
    available_history_budget: int,
    current_history_tokens: int,
    model: ModelProvider,
) -> ResolvedReplayPlan:
    """Return the safest plan for replaying the persisted history of the scope owning ``session`` within the budget.

    ``current_history_tokens`` holds the summary, so a history that fits replays whole even when the summary's estimate,
    padded by its margin, would not fit.
    """
    if current_history_tokens <= available_history_budget:
        return configured_replay_plan(
            history_settings=history_settings,
            estimated_tokens=current_history_tokens,
        )
    summary_tokens = estimate_summary_tokens(session, model)
    if summary_tokens > available_history_budget:
        raise HistorySummaryBudgetError(summary_tokens=summary_tokens, available_tokens=available_history_budget)

    limit_mode, max_limit = _context_window_guard_limit_bounds(session=session, history_settings=history_settings)
    fitting_limit, fitting_tokens = _find_fitting_history_limit_for_budget(
        session=session,
        history_settings=history_settings,
        available_history_budget=available_history_budget,
        limit_mode=limit_mode,
        max_limit=max_limit,
        model=model,
    )
    if fitting_limit > 0:
        policy = HistoryPolicy(mode=limit_mode, limit=fitting_limit)
        return ResolvedReplayPlan(
            mode="limited",
            estimated_tokens=fitting_tokens,
            add_history_to_context=True,
            num_history_runs=policy.num_history_runs,
            num_history_messages=policy.num_history_messages,
            cut_to_fit=True,
        )

    # Zero raw runs still replays history, which is what places the summary before the prompt.
    return ResolvedReplayPlan(
        mode="disabled",
        estimated_tokens=summary_tokens,
        add_history_to_context=True,
        num_history_runs=0,
        cut_to_fit=True,
    )


def _context_window_guard_limit_bounds(
    *,
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
) -> tuple[Literal["runs", "messages"], int]:
    policy = history_settings.policy
    if policy.mode == "messages":
        return "messages", policy.limit or 0
    visible_run_count = len(scope_visible_runs(session))
    return "runs", visible_run_count if policy.mode == "all" else min(policy.limit or 0, visible_run_count)


def _find_fitting_history_limit_for_budget(
    *,
    session: ConversationSession,
    history_settings: ResolvedHistorySettings,
    available_history_budget: int,
    limit_mode: Literal["runs", "messages"],
    max_limit: int,
    model: ModelProvider,
) -> tuple[int, int]:
    if max_limit <= 0 or available_history_budget <= 0:
        return 0, 0

    low = 1
    high = max_limit
    best = 0
    best_tokens = 0
    while low <= high:
        mid = (low + high) // 2
        candidate_tokens = estimate_prompt_visible_history_tokens(
            session=session,
            history_settings=replace(history_settings, policy=HistoryPolicy(mode=limit_mode, limit=mid)),
            model=model,
        )
        if candidate_tokens <= available_history_budget:
            best = mid
            best_tokens = candidate_tokens
            low = mid + 1
        else:
            high = mid - 1
    return best, best_tokens


def log_replay_plan(
    *,
    replay_plan: ResolvedReplayPlan,
    scope: HistoryScope,
    available_history_budget: int,
    current_history_tokens: int,
) -> None:
    """Explain a budget-driven reduction of persisted replay."""
    if replay_plan.mode == "configured":
        return

    if replay_plan.mode == "limited":
        logger.warning(
            "Replay planner reduced persisted replay for this run",
            scope=scope.key,
            num_history_runs=replay_plan.num_history_runs,
            num_history_messages=replay_plan.num_history_messages,
            estimated_tokens=current_history_tokens,
            fitted_tokens=replay_plan.estimated_tokens,
            available_history_budget=available_history_budget,
        )
        return

    logger.warning(
        "Replay planner disabled raw persisted replay for this run",
        scope=scope.key,
        estimated_tokens=current_history_tokens,
        fitted_tokens=replay_plan.estimated_tokens,
        available_history_budget=available_history_budget,
    )


def configured_replay_plan(
    *,
    history_settings: ResolvedHistorySettings,
    estimated_tokens: int,
    add_history_to_context: bool = True,
) -> ResolvedReplayPlan:
    """Preserve the configured replay limits, unless this turn was explicitly barred from stored history."""
    if not add_history_to_context:
        return NO_STORED_HISTORY
    return ResolvedReplayPlan(
        mode="configured",
        estimated_tokens=estimated_tokens,
        add_history_to_context=True,
        num_history_runs=history_settings.policy.num_history_runs,
        num_history_messages=history_settings.policy.num_history_messages,
    )


def has_effective_persisted_replay(*, session: ConversationSession, replay_plan: ResolvedReplayPlan) -> bool:
    """Report whether a summary or permitted raw runs of the scope owning ``session`` will reach the model."""
    if current_summary_text(session) is not None:
        return True
    if not replay_plan.add_history_to_context or replay_plan.num_history_runs == 0:
        return False
    return bool(scope_visible_runs(session))
