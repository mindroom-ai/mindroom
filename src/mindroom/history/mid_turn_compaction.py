"""Compact a long turn between two of its model requests.

The rewrite keeps the leading system messages, the durable prompt and standing turn context, then the summary,
then unread runtime events and live queue state. The next assistant exchange makes those one-shot events foldable.
Without persisted replay the summary is a message of the running turn itself.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from itertools import takewhile
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

from mindroom.agent_loop.model_loop import SendRequest
from mindroom.budgets.run_budget import current_run_cost_budget, current_wall_time_budget
from mindroom.constants import ROUTER_AGENT_NAME
from mindroom.helper_usage import get_helper_usage_owner
from mindroom.history.compaction import (
    ConversationChangedError,
    compact_running_turn,
    compaction_hooks_registered,
    emit_compaction_hook,
    iso_utc_now,
    projected_messages_transcript,
    scope_usage_recorder,
)
from mindroom.history.context_gauge import ContextMeterTelemetry, context_gauge, should_emit_periodic_meter
from mindroom.history.conversation_text import is_own_thread_message
from mindroom.history.message_content import has_in_turn_fallback
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.replay import HistorySummaryBudgetError, scope_visible_runs
from mindroom.history.request_size import request_sizer
from mindroom.history.runtime import compaction_failure_reason, run_scope_compaction_with_lifecycle, try_tier1_prune
from mindroom.history.storage import new_scope_session, read_fold_basis, read_scope_state
from mindroom.history.summarizer import load_summarizer, summarize_runs
from mindroom.history.summary_fork import SummaryFork, holds_fold_basis, remember_fork_frame, warm_frame_key
from mindroom.history.summary_message import (
    compaction_summary_message,
    compaction_summary_text,
    is_compaction_summary,
    mark_summary_follows,
)
from mindroom.history.tool_pruning import (
    PRUNED_TOOL_OUTPUT_VERSION,
    apply_pruned_tool_outputs,
    can_prune_tool_outputs,
    is_prunable_tool_output,
    select_mid_turn_tier1_prune_ids,
)
from mindroom.history.types import MID_TURN_COMPACTION_QUEUED_TEXT, owner_scope
from mindroom.hooks.enrichment import runtime_enrichment_message
from mindroom.hooks.types import EVENT_COMPACTION_AFTER, EVENT_COMPACTION_BEFORE
from mindroom.llm.messages import (
    COMPACTION_STATUS_KEY,
    is_consumable_runtime_event,
    is_media_follow_up,
    is_queued_notice_message,
    is_standing_turn_context,
    stable_serialize,
)
from mindroom.llm.runs import RunRecord, RunStatus, TeamRunRecord
from mindroom.logging_config import get_logger
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    PRIOR_USAGE_BY_RUN_METADATA_KEY,
    PRIOR_USAGE_RUN_METADATA_KEY,
)
from mindroom.run_telemetry import project_turn_usage
from mindroom.session_storage.summary_rows import Fold, summarized_tool_call_ids
from mindroom.token_counting.counts import count, fit_text, utf8_byte_bound
from mindroom.tool_system.runtime_context import live_runtime_config
from mindroom.usage.storage import COMPACTED_REQUESTS_METADATA_KEY, carry_request_usage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from typing import Any

    from mindroom.agent_loop.model_loop import BeforeRequestHook, LoopState, RequestDecision
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.context_gauge import ChildMeterLimits
    from mindroom.history.request_size import RequestSize, RequestSizer
    from mindroom.history.summary_call import SummaryUsageRecorder
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.history.types import (
        CompactionLifecycle,
        CompactionLifecycleProgress,
        CompactionMode,
        CompactionOutcome,
        HistoryPreparationInputs,
        HistoryScope,
        MidTurnCompactionRequest,
        ResolvedHistorySettings,
        ResolvedReplayPlan,
    )
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import ModelProvider, ModelRequest
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.run_storage import RunStorage
    from mindroom.session_storage.store import ConversationStore
    from mindroom.session_storage.summary_rows import FoldBasis
    from mindroom.session_storage.types import ConversationSession
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)

# Run metadata keys holding usage that belongs to the run whose record holds them, which a run seeded from it drops.
_PRIOR_USAGE_KEYS = (PRIOR_USAGE_RUN_METADATA_KEY, PRIOR_USAGE_BY_RUN_METADATA_KEY)
_RUN_USAGE_METADATA_KEYS = frozenset({COMPACTED_REQUESTS_METADATA_KEY, *_PRIOR_USAGE_KEYS})


@dataclass
class _MidTurnCompaction:
    """One run's mid-turn compaction policy and the state it keeps across that run's requests.

    ``scope`` is the history scope the run compacts as, under which its summaries are made and their usage recorded.
    ``storage`` is where the run stores, and ``replay_plan`` is the plan its requests replay the scope's stored history
    under: a fold appends a summary row to the scope when they replay some, and a run that replays none keeps its
    summary as a message of its own. ``prompt_id`` names the turn's prompt, which a fold keeps unless it is a consumed runtime event. Each
    request supplies whether the provider compacts natively, which a text fallback turns off for later requests, and
    which tools tool search defers.
    """

    config: Config
    runtime_paths: RuntimePaths
    scope: HistoryScope
    model: ModelProvider
    model_name: str
    initial_inputs: HistoryPreparationInputs
    storage: RunStorage | None
    replay_plan: ResolvedReplayPlan | None
    prompt_id: str | None
    lifecycle: CompactionLifecycle | None
    turn_recorder: TurnRecorder | None
    allow_tool_output_pruning: bool
    pruned_tool_output_version: int
    execution_identity: ToolExecutionIdentity | None = None
    on_handoff_folded: Callable[[], None] | None = None
    show_tool_limit: bool = True
    child_limits: Callable[[AnyRunRecord], ChildMeterLimits | None] | None = None
    last_meter_at: float | None = None
    # Don't retry failed or ineffective automatic folds until a reload or a new hook on approval resume.
    stopped_config: Config | None = None
    _live: tuple[Config, HistoryPreparationInputs, _Policy | None] = field(init=False)

    def __post_init__(self) -> None:
        self._live = self.config, self.initial_inputs, self._policy_for(self.initial_inputs, self.config)

    @cached_property
    def _sizer(self) -> RequestSizer:
        # Usage anchoring must match the provider that sent the turn's requests, not a reloaded model route.
        return request_sizer(self.model, self.config, self.model_name)

    def _policy_for(self, inputs: HistoryPreparationInputs, config: Config) -> _Policy | None:
        plan = inputs.execution_plan
        if not plan.text_compaction_available:
            return None
        return _Policy(
            inputs=inputs,
            config=config,
            reloaded=config is not self.config,
            sizer=self._sizer,
        )

    def resolve_live(self) -> tuple[HistoryPreparationInputs, _Policy | None]:
        """Return the current history inputs and optional fold policy, recomputing them only on reload."""
        config = live_runtime_config() or self.config
        cached_config, inputs, policy = self._live
        if config is cached_config:
            return inputs, policy

        if config is self.config:
            inputs = self.initial_inputs
            policy = self._policy_for(inputs, config)
        else:
            scope_id = self.scope.scope_id
            settings = self.initial_inputs.history_settings
            if self.scope.kind == "team":
                settings = config.resolve_scope(config.configured_team_name(scope_id)).history_settings
            elif scope_id == ROUTER_AGENT_NAME or scope_id in config.agents:
                settings = config.resolve_scope(scope_id).history_settings
            inputs = resolve_history_preparation_inputs(
                config=config,
                history_settings=settings,
                active_model_name=self.model_name,
                # The reply provider did not change. Only the summary model gets its window from live config.
                active_context_window=self.initial_inputs.execution_plan.active_context_window,
                pin_active_context_window=True,
            )
            name = inputs.execution_plan.compaction_model_name
            # A removed model cannot summarize, and a replacement cannot inherit the pinned provider's window.
            model = config.models.get(name)
            pinned = self.config.models.get(name)
            has_summary_window = model is not None and (
                model.context_window is not None
                or (pinned is not None and model.configured_destination() == pinned.configured_destination())
            )
            policy = self._policy_for(inputs, config) if has_summary_window else None
        self._live = config, inputs, policy
        return inputs, policy

    def _meter_telemetry(self, state: LoopState) -> ContextMeterTelemetry:
        record, identity = state.record, self.model.identity
        owns_turn = state.run.history_scope in (None, self.scope)
        # Match terminal telemetry: only the context budget, not pricing, follows reloads.
        usage = project_turn_usage(
            record,
            self.config,
            model_provider=identity.provider,
            model_id=identity.id,
            started_monotonic=state.started_monotonic,
            include_subagents=owns_turn,
        )
        wall = current_wall_time_budget()
        budget = current_run_cost_budget()
        child_limits = self.child_limits(record) if self.child_limits is not None else None
        scope_key = child_limits.scope_key if child_limits is not None else None
        return ContextMeterTelemetry(
            step=(record.model_calls or 0) + 1,
            max_steps=state.model_call_budget.limit if state.model_call_budget is not None else None,
            tool_calls=record.counted_tool_calls,
            max_tool_calls=state.max_tool_calls_per_turn if self.show_tool_limit else None,
            elapsed_seconds=usage.elapsed_seconds,
            cost_usd=usage.cost_usd,
            cost_partial=usage.cost_unknown,
            subagents_usd=usage.subagents_usd,
            subagents_partial=usage.subagents_cost_unknown,
            wall_elapsed_seconds=wall.elapsed_seconds() if wall is not None else None,
            wall_limit_seconds=wall.seconds if wall is not None else None,
            budget=budget.meter_snapshot(scope_key=scope_key) if budget is not None else None,
            child_limits=child_limits,
        )

    def meter_elapsed(self, state: LoopState) -> float:
        """Time since a meter, even when it was removed by a fold, or since the turn began."""
        anchor = self.last_meter_at if self.last_meter_at is not None else state.started_monotonic
        return 0.0 if anchor is None else monotonic() - anchor

    def maybe_emit_gauge(
        self,
        state: LoopState,
        request: ModelRequest,
        size: RequestSize,
        *,
        warn_trigger: int | None = None,
        fold_trigger: int | None = None,
        limit: int | None,
    ) -> None:
        notice = context_gauge(
            request,
            size,
            self.model,
            warn_trigger=warn_trigger,
            fold_trigger=fold_trigger,
            limit=limit,
            session=scope_fold[1] if (scope_fold := self.scope_fold) is not None else None,
            telemetry=lambda: self._meter_telemetry(state),
            staged_input=bool(state.staged_message_ids),
            since_last_meter=self.meter_elapsed(state),
        )
        if notice is not None:
            state.messages.append(notice)
            self.last_meter_at = monotonic()

    @property
    def scope_fold(self) -> tuple[ConversationStore, ConversationSession] | None:
        """Return the store and session a fold appends its summary row to, checked once for the fold to use.

        None when the run's requests replay no history or the run stores in no scope, so its folds stay within it.
        """
        storage = self.storage
        if storage is None or storage.store is None or storage.scope is None:
            return None
        replays_history = self.replay_plan is not None and self.replay_plan.add_history_to_context
        return (storage.store, storage.session) if replays_history else None


@dataclass(frozen=True)
class _Layout:
    """How one request divides into kept and folded messages."""

    leading: int
    before_summary: tuple[Message, ...]
    after_summary: tuple[Message, ...]
    # Replayed messages of earlier turns, which the scope summary or the stored runs it folds already cover.
    history: tuple[Message, ...]
    # This turn's folded messages, oldest first, with each tool batch whole.
    folded: tuple[Message, ...]
    prompt: Message | None
    prompt_before_summary: bool
    prompt_folded: bool
    handoff_folded: bool
    previous_run_local_summary: str | None

    @property
    def prompt_remains(self) -> bool:
        """Whether the prompt stays verbatim, even if it moves after the summary."""
        return self.prompt is not None and not self.prompt_folded

    @property
    def kept(self) -> tuple[Message, ...]:
        """Return the whole kept turn body for sizing."""
        return (*self.before_summary, *self.after_summary)


def mid_turn_compaction_hook(
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    scope: HistoryScope,
    model_name: str,
    model: ModelProvider,
    history_settings: ResolvedHistorySettings,
    storage: RunStorage | None,
    replay_plan: ResolvedReplayPlan | None,
    prompt_id: str | None,
    lifecycle: CompactionLifecycle | None,
    turn_recorder: TurnRecorder | None,
    execution_identity: ToolExecutionIdentity | None = None,
    inputs: HistoryPreparationInputs | None = None,
    allow_tool_output_pruning: bool = True,
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION,
    on_handoff_folded: Callable[[], None] | None = None,
    show_tool_limit: bool = True,
    child_limits: Callable[[AnyRunRecord], ChildMeterLimits | None] | None = None,
) -> BeforeRequestHook:
    """Return the pre-request hook that compacts one run's long turn before a request that would exceed its window.

    A fold lands in the scope of ``storage`` when the run's requests replay its stored history under ``replay_plan``;
    ``lifecycle`` shows the fold through the reply's notices and ``turn_recorder`` records the folded calls for an
    interrupted record. Refreshes the compaction policy after a config reload without changing the request sizer.
    """
    resolved = inputs or resolve_history_preparation_inputs(
        config=config,
        history_settings=history_settings,
        active_model_name=model_name,
    )
    compaction = _MidTurnCompaction(
        config=config,
        runtime_paths=runtime_paths,
        scope=scope,
        model=model,
        model_name=resolved.execution_plan.active_model_name or model_name,
        initial_inputs=resolved,
        storage=storage,
        replay_plan=replay_plan,
        prompt_id=prompt_id,
        lifecycle=lifecycle,
        turn_recorder=turn_recorder,
        allow_tool_output_pruning=allow_tool_output_pruning,
        pruned_tool_output_version=pruned_tool_output_version,
        execution_identity=execution_identity,
        on_handoff_folded=on_handoff_folded,
        show_tool_limit=show_tool_limit,
        child_limits=child_limits,
    )

    async def hook(state: LoopState) -> RequestDecision:
        await _prepare_request(compaction, state)
        return SendRequest()

    return hook


def without_run_usage(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a run's metadata for seeding a new run, without the usage and prepared context that belong to that run.

    That is the usage of the requests its mid-turn folds carried out of its messages, the usage its turn spent before
    it (``with_prior_usage``), and the prepared context it published, which the new run publishes for its own request.
    """
    if metadata is None:
        return None
    seeded = {key: value for key, value in metadata.items() if key not in _RUN_USAGE_METADATA_KEYS}
    ai_run = seeded.get(AI_RUN_METADATA_KEY)
    if isinstance(ai_run, dict):
        seeded[AI_RUN_METADATA_KEY] = {key: value for key, value in ai_run.items() if key != "prepared_context"}
    return seeded


@dataclass(frozen=True)
class _Fold:
    """A fold's summary message, estimated rewritten size, and optional deferred commit callback."""

    summary_message: Message
    rewritten_tokens: int
    commit: Callable[[], Awaitable[None]] | None = None


@dataclass(frozen=True)
class _Policy:
    """The resolved compaction plan for one model request."""

    inputs: HistoryPreparationInputs
    config: Config
    reloaded: bool
    # How the requests of the run's loop are sized.
    sizer: RequestSizer


def _mid_turn_trigger(policy: _Policy, request: ModelRequest) -> int | None:
    """Pre-reply owns the soft trigger until the current turn has an exchange, including on resume."""
    limit, native = policy.inputs.execution_plan.limit_tokens, request.native_compaction
    if (
        limit is not None
        and policy.sizer.model.capabilities.native_compaction_client_triggered
        and native is not None
        and native.threshold is not None
        and any(message.role == "assistant" and not message.from_history for message in request.messages)
    ):
        return min(limit, native.threshold)
    return limit


async def _size_request_if_compaction_due(
    compaction: _MidTurnCompaction,
    policy: _Policy,
    state: LoopState,
    live_request: ModelRequest,
    *,
    requested: bool,
) -> RequestSize | None:
    """Return the sized request when compaction should proceed, pruning first or emitting the gauge when not."""
    # Sizing can tokenize the whole request, so it stays off the event loop that serves every room.
    request_size = await asyncio.to_thread(policy.sizer.size, live_request)
    if requested:
        return request_size
    trigger = _mid_turn_trigger(policy, live_request)
    if trigger is None:
        return None
    scope_fold = compaction.scope_fold
    if request_size.tokens > trigger and scope_fold is not None:
        request_size = (
            await _prune_before_fold(
                policy,
                state,
                scope_fold,
                live_request,
                request_size,
                trigger=trigger,
                allowed=compaction.allow_tool_output_pruning,
                pruned_tool_output_version=compaction.pruned_tool_output_version,
            )
            or request_size
        )
    if request_size.tokens > trigger:
        return request_size
    request = state.request()
    plan = policy.inputs.execution_plan
    warning = plan.trigger_tokens
    if (native := request.native_compaction) is not None and native.threshold is not None:
        warning = native.threshold
    compaction.maybe_emit_gauge(
        state,
        request,
        request_size,
        warn_trigger=min(trigger, warning) if warning is not None else trigger,
        fold_trigger=trigger,
        limit=plan.limit_tokens,
    )
    return None


async def _maybe_emit_meter_without_full_size(
    compaction: _MidTurnCompaction,
    state: LoopState,
    request: ModelRequest,
    *,
    limit: int | None,
) -> None:
    if not state.record.model_calls or not should_emit_periodic_meter(
        request,
        compaction.model,
        staged_input=bool(state.staged_message_ids),
        since_last_meter=compaction.meter_elapsed(state),
    ):
        return
    size = await asyncio.to_thread(compaction._sizer.size_from_anchor, request)
    if size is not None:
        compaction.maybe_emit_gauge(state, state.request(), size, limit=limit)


def _sync_tool_executions(record: AnyRunRecord, changed: dict[str, Message]) -> None:
    for execution in reversed(record.tools or []):
        if (updated := changed.pop(execution.tool_call_id, None)) is not None:
            execution.result = stable_serialize(updated.content)
            execution.is_error = updated.tool_call_error
        if not changed:
            break


def _rewrite_orphaned_compaction_results(state: LoopState, *, active_call_ids: set[str]) -> None:
    """Correct queued results whose requests did not survive a persisted pause."""
    unsent = takewhile(lambda msg: msg.role != "assistant" and not msg.from_history, reversed(state.messages))
    changed: dict[str, Message] = {}
    for msg in unsent:
        call_id = msg.tool_call_id
        if (
            msg.role == "tool"
            and msg.tool_name == "compact_context"
            and call_id is not None
            and call_id not in active_call_ids
            and isinstance(msg.content, str)
            and msg.content.startswith(MID_TURN_COMPACTION_QUEUED_TEXT)
        ):
            suffix = msg.content.removeprefix(MID_TURN_COMPACTION_QUEUED_TEXT)
            msg.content = "Mid-turn compaction skipped: the run paused before compaction could run." + suffix
            changed.setdefault(call_id, msg)
    _sync_tool_executions(state.record, changed)


def _report_manual_compaction(
    state: LoopState,
    request: MidTurnCompactionRequest | None,
    *,
    strict: bool,
    failure: str | None = None,
) -> None:
    if request is None:
        return
    notice = (
        f"Error: Mid-turn compaction failed ({failure}); context was NOT compacted."
        if failure is not None
        else "Mid-turn compaction skipped: nothing new to compact beyond the existing summary."
    )
    # Only the current tool batch is unsent. Earlier results (even if IDs were reused) are a cached prefix.
    unsent = takewhile(lambda msg: msg.role != "assistant" and not msg.from_history, reversed(state.messages))
    trailing = {msg.tool_call_id: msg for msg in unsent if msg.role == "tool" and msg.tool_call_id is not None}
    changed = {
        call_id: msg
        for call_id, msg in trailing.items()
        if call_id in request.tool_call_ids
        and isinstance(msg.content, str)
        and msg.content.startswith(MID_TURN_COMPACTION_QUEUED_TEXT)
    }
    for message in changed.values():
        # A job notice may already have been acknowledged and appended to the optimistic result.
        message.content = notice + message.get_content_string().removeprefix(MID_TURN_COMPACTION_QUEUED_TEXT)
        message.tool_call_error = failure is not None
    if not changed:
        if strict and trailing:
            # A media follow-up can trail the tool result and must stay last for strict continuation.
            call_id, last = next(iter(trailing.items()))
            if isinstance(last.content, list):
                last.content = [*last.content, {"type": "text", "text": notice}]
            else:
                last.content = f"{last.content}\n\n{notice}" if last.content else notice
            changed[call_id] = last
        else:
            state.messages.append(runtime_enrichment_message(COMPACTION_STATUS_KEY, notice, event="notice"))
    _sync_tool_executions(state.record, changed)


async def _prepare_request(compaction: _MidTurnCompaction, state: LoopState) -> None:  # noqa: C901 - fold lifecycle
    requests = state.run.compaction_requests
    request = requests.pop(compaction.scope, None) if requests is not None else None
    active_call_ids = set(request.tool_call_ids if request is not None else ())
    # Member results can request a fold in another scope of the same live turn.
    if requests is not None:
        active_call_ids.update(call_id for queued in requests.values() for call_id in queued.tool_call_ids)
    _rewrite_orphaned_compaction_results(state, active_call_ids=active_call_ids)

    inputs, policy = compaction.resolve_live()
    plan = inputs.execution_plan
    messages = state.messages
    live_request = state.request()
    scope_fold = compaction.scope_fold
    if scope_fold is not None:
        store, session = scope_fold
        remember_fork_frame(warm_frame_key(store.identity_key, owner_scope(session), session.session_id), live_request)
    requested = request is not None
    report = partial(
        _report_manual_compaction,
        state,
        request,
        strict=compaction.model.capabilities.strict_tool_continuation,
    )
    if policy is None or (
        not requested
        and (compaction.stopped_config is policy.config or not plan.automatic_compaction or plan.limit_tokens is None)
    ):
        report(failure="compaction is unavailable under the current configuration")
        await _maybe_emit_meter_without_full_size(compaction, state, live_request, limit=plan.limit_tokens)
        return
    try:
        request_size = await _size_request_if_compaction_due(
            compaction,
            policy,
            state,
            live_request,
            requested=requested,
        )
        if request_size is None:
            return
        layout = _layout(messages, compaction.prompt_id, scoped=scope_fold is not None)
        if not layout.folded and all(is_compaction_summary(message) for message in layout.history):
            # Nothing but an earlier summary would fold, so compacting again cannot shrink the request.
            report()
            return
        hook_mode: CompactionMode = "manual" if requested else "auto"
        fold = await _summarize(
            compaction,
            policy,
            layout,
            messages,
            state.record,
            scope_fold,
            request_size.tokens,
            # Size the lead request with staged input, but do not let a summary fork read it yet.
            replace(live_request, messages=tuple(state.history_messages)) if state.staged_message_ids else live_request,
            # The rewritten request replays no checkpoint, which the summary replaced.
            lambda rewritten: compaction.model.request_tokens(
                replace(state.request(rewritten), native_compaction=None),
            ),
            hook_mode=hook_mode,
            focus=request.focus if request is not None else None,
        )
        if isinstance(fold, str):
            report(failure=fold)
            # A failed manual compact_context request must not stop automatic compaction.
            if not requested:
                compaction.stopped_config = policy.config
            return
        if fold.commit is not None:  # Scoped folds already checked fit before committing.
            _require_fit(policy, fold.rewritten_tokens, fold.summary_message)
    except ConversationChangedError:
        # Stale basis or rejected append is transient: another writer changed the scope, so a later request can retry.
        report(failure="the conversation changed during compaction")
        return
    except Exception as error:
        if not requested:
            raise
        logger.exception("Could not prepare the requested mid-turn compaction", run_id=state.record.run_id)
        report(failure=compaction_failure_reason(error))
        return
    await _finish_fold(compaction, state, policy, fold, folded_messages=layout.folded, requested=requested)


async def _finish_fold(
    compaction: _MidTurnCompaction,
    state: LoopState,
    policy: _Policy,
    fold: _Fold,
    *,
    folded_messages: Sequence[Message],
    requested: bool,
) -> None:
    if fold.commit is not None:
        await fold.commit()
    if state.run.tool_output_reader is not None:
        # The scoped checkpoint is still cancelled on disk, so only this run can recall its new folds yet.
        state.run.tool_output_reader.remember_folded(folded_messages)
    _disable_native_compaction(
        state,
        requested=requested,
        client_triggered=compaction.model.capabilities.native_compaction_client_triggered,
    )
    limit = policy.inputs.execution_plan.limit_tokens
    if limit is not None and fold.rewritten_tokens > limit:
        # What stays (system prompt, tools, summary, prompt) exceeds the replay window on its own; compacting again
        # would only summarize each new tool result before the model ever saw it.
        logger.warning(
            "Compacted request still exceeds the replay window; not compacting again",
            run_id=state.record.run_id,
        )
        compaction.stopped_config = policy.config
    else:
        # A manual fold that brings the request under budget re-enables automatic compaction.
        compaction.stopped_config = None


async def _prune_before_fold(
    policy: _Policy,
    state: LoopState,
    scope_fold: tuple[ConversationStore, ConversationSession],
    live_request: ModelRequest,
    before: RequestSize,
    *,
    trigger: int,
    allowed: bool,
    pruned_tool_output_version: int,
) -> RequestSize | None:
    store, session = scope_fold
    if has_in_turn_fallback(state.messages) or not can_prune_tool_outputs(
        policy.sizer.model,
        live_request,
        session.runs,
        allowed=allowed,
    ):
        return None
    pruned = read_scope_state(session).pruned_tool_output_map()
    if not (candidates := select_mid_turn_tier1_prune_ids(state.messages, already_pruned=pruned)):
        return None
    visible_runs = scope_visible_runs(session)
    # Replay can strip media that made a stored result ineligible for sticky pruning.
    eligible = {msg.id for run in visible_runs for msg in run.messages if is_prunable_tool_output(msg)}
    if not (ids := tuple(result_id for result_id in candidates if result_id in eligible)):
        return None
    messages = apply_pruned_tool_outputs(state.messages, dict.fromkeys(ids, pruned_tool_output_version))
    trial_request = replace(state.request(messages), native_compaction=None)
    trial = await try_tier1_prune(
        sizer=policy.sizer,
        storage=store,
        session=session,
        visible_runs=visible_runs,
        add_ids=ids,
        trial_request=trial_request,
        before=before,
        sizing_basis=(live_request, before),
        target_tokens=trigger,
        limit_tokens=None,
        pruned_tool_output_version=pruned_tool_output_version,
        avoided_log_message="Tier-1 mid-turn tool output pruning avoided LLM compaction",
        storage_error_message="Could not persist mid-turn tool output pruning",
        run_id=state.record.run_id,
    )
    if trial is None:
        return None
    state.messages[:] = messages
    state.request_template = replace(state.request_template, native_compaction=None)
    remember_fork_frame(warm_frame_key(store.identity_key, owner_scope(session), session.session_id), trial_request)
    return trial


def _disable_native_compaction(state: LoopState, *, requested: bool, client_triggered: bool) -> None:
    if state.request_template.native_compaction is None:
        return
    if requested:
        logger.info(
            "Mid-turn compaction requested on native compaction route; compacted as text",
            run_id=state.record.run_id,
        )
    elif client_triggered:
        logger.info("Client-triggered mid-turn compaction used a text summary", run_id=state.record.run_id)
    else:
        # The provider's own compaction could not keep this request within the window.
        logger.warning(
            "Native compaction left the request over its limit; compacted as text",
            run_id=state.record.run_id,
        )
    # The fold replaced the checkpoints the provider's compaction replayed, so the loop's later requests carry no
    # native settings: each route sends them as plain requests, and this hook sizes and compacts them as text.
    state.request_template = replace(state.request_template, native_compaction=None)


def _mid_turn_fork(policy: _Policy, live_request: ModelRequest, *, prompt_kept: bool) -> SummaryFork | None:
    plan = policy.inputs.execution_plan
    # A warm fork would send on the turn-start provider, even if the live model has the same identity.
    if policy.reloaded or plan.compaction_context_window is None:
        return None
    return SummaryFork(
        sizer=policy.sizer,
        request=live_request,
        context_window=plan.compaction_context_window,
        reserve_tokens=plan.reserve_tokens,
        mid_turn=True,
        prompt_kept=prompt_kept,
    )


async def _summarize(
    compaction: _MidTurnCompaction,
    policy: _Policy,
    layout: _Layout,
    messages: list[Message],
    record: AnyRunRecord,
    scope_fold: tuple[ConversationStore, ConversationSession] | None,
    request_tokens: int,
    live_request: ModelRequest,
    size_request: Callable[[list[Message]], int],
    *,
    hook_mode: CompactionMode = "auto",
    focus: str | None = None,
) -> _Fold | str:
    """Fold the history and every exchange of the turn into a summary and rewrite the request.

    ``request_tokens`` sized the request before the fold and ``size_request`` estimates a request of given messages.
    Returns a prepared fold or a redacted failure reason when the request is unchanged.
    """
    # Replay limits trim history; the running turn's own tool results must all reach the summary.
    settings = replace(policy.inputs.history_settings, max_tool_calls_from_history=None)
    inputs = replace(policy.inputs, history_settings=settings)
    plan = inputs.execution_plan
    limit = plan.limit_tokens
    try:
        # What the fold keeps is this reply's static prompt, so the summary gets the history budget left beside it.
        kept_tokens = await asyncio.to_thread(size_request, [*messages[: layout.leading], *layout.kept])
        kept_limit = limit if scope_fold is not None else plan.fit_limit_tokens
        if kept_limit is not None and kept_tokens >= kept_limit and (scope_fold is not None or hook_mode == "manual"):
            logger.warning("Request exceeds its window without history; not compacting", run_id=record.run_id)
            return "non-history turn content already fills the context window"
        if scope_fold is None:
            budget_limit = limit if limit is not None and kept_tokens < limit else plan.fit_limit_tokens
            # Without a stored session to append a summary row to, replayed history is summarized with the turn's
            # exchanges, each message as a snapshot of its own.
            snapshots = [
                *(_snapshot_run(record, [message], None) for message in layout.history),
                *_snapshots(record, layout, inputs),
            ]
            summary, summary_model = await summarize_runs(
                await asyncio.to_thread(
                    load_summarizer,
                    plan,
                    inputs.history_settings,
                    config=policy.config,
                    runtime_paths=compaction.runtime_paths,
                    execution_identity=compaction.execution_identity,
                    active_model=compaction.model,
                    active_config=compaction.config,
                    session_id=record.session_id or "",
                    scope=compaction.scope,
                    on_usage=_summary_usage_recorder(compaction, record),
                    focus=focus,
                ),
                layout.previous_run_local_summary,
                snapshots,
                fork=_mid_turn_fork(policy, live_request, prompt_kept=layout.prompt_remains),
                max_summary_tokens=None if budget_limit is None else max(0, budget_limit - kept_tokens),
                model=compaction.model,
            )
            summary_message = compaction_summary_message(summary, run_local=True)
            rewritten = _rewritten_messages(messages, layout, summary_message)
            # Sizing can tokenize the whole request, so it stays off the event loop that serves every room.
            rewritten_tokens = await asyncio.to_thread(size_request, rewritten)
            compacted_run_count = 1 if (layout.folded and not layout.history) else None

            async def commit_run_local() -> None:
                session_runs = compaction.storage.session.runs if compaction.storage is not None else ()
                transcript = (
                    projected_messages_transcript(
                        layout.history,
                        layout.folded,
                        record=record,
                        session_runs=session_runs,
                    )
                    if compaction_hooks_registered()
                    else ()
                )
                workspace_root = await emit_compaction_hook(
                    event_name=EVENT_COMPACTION_BEFORE,
                    scope=compaction.scope,
                    transcript=transcript,
                    session_id=record.session_id or "",
                    token_count_before=request_tokens,
                    kind="run_local",
                    mode=hook_mode,
                    compacted_run_count=compacted_run_count,
                )
                _apply_rewrite(messages, rewritten, layout, record, mark_stem=False)
                await emit_compaction_hook(
                    event_name=EVENT_COMPACTION_AFTER,
                    scope=compaction.scope,
                    transcript=transcript,
                    session_id=record.session_id or "",
                    token_count_before=request_tokens,
                    token_count_after=rewritten_tokens,
                    compaction_summary=summary,
                    kind="run_local",
                    mode=hook_mode,
                    summary_model=summary_model,
                    compacted_at=iso_utc_now(),
                    compacted_run_count=compacted_run_count,
                    workspace_root=workspace_root,
                )

            return _Fold(summary_message, rewritten_tokens, commit=commit_run_local)
        store, session = scope_fold
        return await _compact_scope(
            compaction,
            policy,
            inputs,
            layout,
            messages,
            record,
            request_tokens,
            live_request,
            size_request,
            store=store,
            session=session,
            max_summary_tokens=None if limit is None else limit - kept_tokens,
            hook_mode=hook_mode,
            focus=focus,
        )
    except ConversationChangedError:
        raise
    except Exception as error:
        logger.exception("Mid-turn compaction failed; continuing without it", run_id=record.run_id)
        return compaction_failure_reason(error)


async def _select_scope_fold_fork(
    policy: _Policy,
    live_request: ModelRequest,
    *,
    layout: _Layout,
    basis: FoldBasis,
    scope: HistoryScope,
    session_id: str,
    run_id: str,
) -> SummaryFork | None:
    """Return the warm summary fork when the live history still matches ``basis``, else log the fallback."""
    if policy.reloaded:
        return None
    basis_matches = await asyncio.to_thread(
        holds_fold_basis,
        layout.history,
        basis_summary=basis.summary,
        basis_runs=basis.runs,
        scope=scope,
        pruned_tool_outputs=basis.pruned_tool_outputs,
    )
    if basis_matches:
        return _mid_turn_fork(policy, live_request, prompt_kept=layout.prompt_remains)
    logger.info(
        "Mid-turn compaction fork skipped; falling back to XML summary",
        run_id=run_id,
        session_id=session_id,
        scope=scope.key,
        compaction_strategy="xml",
        fork_skip_reason="fold_basis_mismatch",
    )
    return None


async def _compact_scope(
    compaction: _MidTurnCompaction,
    policy: _Policy,
    inputs: HistoryPreparationInputs,
    layout: _Layout,
    messages: list[Message],
    record: AnyRunRecord,
    request_tokens: int,
    live_request: ModelRequest,
    size_request: Callable[[list[Message]], int],
    *,
    store: ConversationStore,
    session: ConversationSession,
    max_summary_tokens: int | None,
    hook_mode: CompactionMode = "auto",
    focus: str | None = None,
) -> _Fold | str:
    """Append one summary row to ``session``'s scope, covering its runs after the latest row and this run's exchanges.

    The append stores the run's folded part with the row and leaves the turn's session as the store holds it, and
    once the row is stored, the run's request and record follow. A summary over ``max_summary_tokens`` is not
    stored, and the request stays as it was.
    """
    basis = await asyncio.to_thread(read_fold_basis, store, session)
    if basis is None:
        logger.warning("Mid-turn compaction skipped because the conversation changed", run_id=record.run_id)
        raise ConversationChangedError
    scope = owner_scope(session)
    fork = await _select_scope_fold_fork(
        policy,
        live_request,
        layout=layout,
        basis=basis,
        scope=scope,
        session_id=session.session_id,
        run_id=record.run_id,
    )
    fold = _fold(record, layout)
    folded_calls = _folded_calls(fold)
    prepared: tuple[Message, list[Message]] | None = None
    committed_summary: list[Message] = []

    def size_rewritten(summary: str) -> int:
        nonlocal prepared
        summary_message = compaction_summary_message(summary, run_local=False)
        rewritten = _rewritten_messages(messages, layout, summary_message)
        rewritten_tokens = size_request(rewritten)
        # Verify exact rewritten provider request fit before hooks, SQLite commit, live mutation, or notices.
        _require_fit(policy, rewritten_tokens, summary_message)
        prepared = (summary_message, rewritten)
        return rewritten_tokens

    def on_commit(_summary: str) -> None:
        # Runs together with the row's commit, so a stopped or failed reply's record leaves the folded calls out.
        assert prepared is not None
        summary_message, rewritten = prepared
        committed_summary.append(summary_message)
        if compaction.turn_recorder is not None:
            compaction.turn_recorder.record_folded_tool_calls(folded_calls, prompt_folded=layout.prompt_folded)
        if layout.handoff_folded and compaction.on_handoff_folded is not None:
            compaction.on_handoff_folded()
        _apply_rewrite(messages, rewritten, layout, record, mark_stem=True)

    plan = inputs.execution_plan
    snapshots = _snapshots(record, layout, inputs)

    conversation_changed = False

    async def compact(
        _progress: Callable[[CompactionLifecycleProgress], Awaitable[None]] | None,
        complete: Callable[[CompactionOutcome], Awaitable[CompactionOutcome]],
        on_model_attempt: Callable[[str], None],
    ) -> CompactionOutcome:
        nonlocal conversation_changed
        # One fold writes one row, so there is no per-chunk progress to report.
        try:
            return await compact_running_turn(
                storage=store,
                session=session,
                basis=basis,
                fold=fold,
                snapshots=snapshots,
                summarizer=await asyncio.to_thread(
                    load_summarizer,
                    inputs.execution_plan,
                    inputs.history_settings,
                    config=policy.config,
                    runtime_paths=compaction.runtime_paths,
                    execution_identity=compaction.execution_identity,
                    active_model=compaction.model,
                    active_config=compaction.config,
                    session_id=session.session_id,
                    scope=scope,
                    focus=focus,
                    on_model_attempt=on_model_attempt,
                    # A first turn's fold records its summary usage before any run of the conversation is stored.
                    on_usage=scope_usage_recorder(
                        store,
                        session.session_id,
                        initial_session=new_scope_session(session_id=session.session_id, scope=scope),
                    ),
                ),
                # The size that triggered this compaction, so the history budget sees what the request needs.
                before_tokens=request_tokens,
                replay_window_tokens=plan.replay_window_tokens,
                threshold_tokens=plan.trigger_threshold_tokens,
                available_history_budget=plan.limit_tokens,
                max_summary_tokens=max_summary_tokens,
                model=compaction.model,
                on_commit=on_commit,
                # Size the prospective rewritten request before SQLite commit.
                rewritten_request_tokens=size_rewritten,
                complete=complete,
                fork=fork,
                hook_mode=hook_mode,
            )
        except ConversationChangedError:
            conversation_changed = True
            raise

    # Tool-triggered folds report "manual" to hooks (hook_mode) while reply notices always track them as "auto".
    notice_mode: CompactionMode = "auto"
    result = await run_scope_compaction_with_lifecycle(
        mode=notice_mode,
        session_id=session.session_id,
        scope=scope,
        execution_plan=plan,
        history_budget=plan.limit_tokens,
        current_history_tokens=request_tokens,
        runs_before=len(basis.runs) + 1,
        compaction_lifecycle=compaction.lifecycle,
        compact=compact,
    )
    if conversation_changed:
        raise ConversationChangedError
    if result.outcome is None or not committed_summary:
        return result.failure_reason or "no summary was committed"
    return _Fold(committed_summary[0], result.outcome.after_tokens)


def _fold(record: AnyRunRecord, layout: _Layout) -> Fold:
    """Return what this fold takes out of the running run, from the live request and run tree.

    The run's messages are written only when the run ends, so the request's folded exchanges and the member runs that
    ended so far are the fold's part of the turn; a member an earlier fold of the run took stays that fold's.
    """
    members = record.ended_member_runs if isinstance(record, TeamRunRecord) else []
    return Fold(run=record, messages=layout.folded, member_run_ids=frozenset(member.run_id for member in members))


def _folded_calls(fold: Fold) -> set[str]:
    """Return the tool calls ``fold`` summarizes, as the store reads them back from the rows the fold flags."""
    members = fold.run.ended_member_runs if isinstance(fold.run, TeamRunRecord) else []
    return summarized_tool_call_ids(
        [message.to_dict() for message in fold.messages],
        [tool.to_dict() for member in members if member.run_id in fold.member_run_ids for tool in member.tools or []],
    )


def _require_fit(policy: _Policy, tokens: int, summary_message: Message) -> None:
    """Refuse to send a rewritten request whose kept messages and summary exceed the model's own window."""
    fit_limit = policy.inputs.execution_plan.fit_limit_tokens
    if fit_limit is None or tokens <= fit_limit:
        return
    summary_tokens = count(policy.sizer.model.token_counter, str(summary_message.content))
    raise HistorySummaryBudgetError(
        summary_tokens=summary_tokens,
        available_tokens=max(0, fit_limit - (tokens - summary_tokens)),
    )


def _layout(messages: list[Message], prompt_id: str | None, *, scoped: bool) -> _Layout:
    """Split a request into kept messages, replayed history, and this turn's messages to fold.

    A run-local summary this run already wrote seeds the next run-local summary; a scoped compaction folds it into
    the snapshots instead, since the scope summary never saw it.
    """
    leading = next(
        (index for index, message in enumerate(messages) if message.role != "system"),
        len(messages),
    )
    body = messages[leading:]
    prompt = _current_prompt(body, prompt_id)
    exchanges = _exchanges(body)
    # Assistant messages always head exchanges; tool results can look back without moving a steering update.
    last_answer = next(
        (
            i
            for i in range(len(exchanges) - 1, -1, -1)
            if not exchanges[i][0].from_history and exchanges[i][0].role == "assistant"
        ),
        -1,
    )
    before_summary: list[Message] = []
    after_summary: list[Message] = []
    history: list[Message] = []
    folded: list[Message] = []
    previous: str | None = None
    for index, exchange in enumerate(exchanges):
        head = exchange[0]
        if head.from_history:
            history.extend(exchange)
        elif is_queued_notice_message(head):
            after_summary.extend(exchange)
        elif is_consumable_runtime_event(head):
            (after_summary if index > last_answer else folded).extend(exchange)
        elif head is prompt or is_standing_turn_context(head):
            before_summary.extend(exchange)
        elif is_compaction_summary(head) and not scoped:
            previous = compaction_summary_text(head)
        else:
            folded.extend(exchange)
    return _Layout(
        leading=leading,
        before_summary=tuple(before_summary),
        after_summary=tuple(after_summary),
        history=tuple(history),
        folded=tuple(folded),
        prompt=prompt,
        prompt_before_summary=prompt is not None and any(message is prompt for message in before_summary),
        prompt_folded=any(message.meta.runtime_event == "wake" for message in folded),
        handoff_folded=any(message.meta.runtime_event == "handoff" for message in folded),
        previous_run_local_summary=previous,
    )


def _exchanges(messages: Sequence[Message]) -> list[list[Message]]:
    """Group each message with the tool results that answer it, so a tool batch is never split.

    A tool result joins the latest assistant tool call even when another message sits between them; that message
    stays its own exchange.
    """
    exchanges: list[list[Message]] = []
    calls: list[Message] | None = None
    for message in messages:
        if message.role == "tool" and calls is not None:
            calls.append(message)
            continue
        exchanges.append([message])
        if message.role == "assistant":
            calls = exchanges[-1] if message.tool_calls else None
    return exchanges


def _current_prompt(messages: Sequence[Message], prompt_id: str | None) -> Message | None:
    """Return the turn's current user message: the one bound by id, else the first stored user message of the turn."""
    if prompt_id is not None:
        return next((message for message in reversed(messages) if message.id == prompt_id), None)
    return next(
        (
            message
            for message in messages
            if message.role == "user"
            and not message.from_history
            and not message.is_turn_context
            and not is_compaction_summary(message)
            and not is_queued_notice_message(message)
            and (not is_consumable_runtime_event(message) or message.meta.runtime_event == "wake")
            and not is_own_thread_message(message)
            and not is_media_follow_up(message)
            and not message.meta.thread_context_note
        ),
        None,
    )


def _snapshots(record: AnyRunRecord, layout: _Layout, inputs: HistoryPreparationInputs) -> list[RunRecord]:
    """Return one completed run per folded message, oldest first, the first led by the prompt and the run's metadata.

    Separate runs let the summary chunker size the turn with the summary model's own estimator and summarize it in
    as many chunks as it needs, without truncating any message that fits a summary input by itself. The request keeps
    a tool batch whole, but a parallel batch can exceed one summary input; each tool result names its own tool and
    arguments in the summary input, so it needs no call message beside it.
    """
    snapshots: list[RunRecord] = []
    budget_tokens = inputs.execution_plan.summary_input_budget_tokens or 0
    for index, message in enumerate(layout.folded):
        lead = (
            (_prompt_context(layout.prompt, budget_tokens),)
            if index == 0 and layout.prompt_before_summary and layout.prompt is not None
            else ()
        )
        # The run's metadata is the same for every message, so only the first snapshot shows it to the summarizer.
        metadata = deepcopy(record.metadata) if index == 0 else None
        snapshots.append(_snapshot_run(record, [*lead, message], metadata))
    return snapshots


def _snapshot_run(record: AnyRunRecord, messages: Sequence[Message], metadata: dict[str, Any] | None) -> RunRecord:
    """Return a completed copy of part of the running turn under a fresh snapshot run id."""
    return RunRecord(
        run_id=f"{record.run_id}:fold:{uuid4().hex}",
        session_id=record.session_id,
        status=RunStatus.completed,
        messages=[deepcopy(message) for message in messages],
        metadata=metadata,
        created_at=record.created_at,
    )


def _prompt_context(prompt: Message, budget_tokens: int) -> Message:
    """Return a copy of the prompt for the summarizer's context, bounded so the message beside it always fits.

    The prompt stays in the request verbatim, so the summary only needs enough of it to know what the work was for:
    at most a quarter of the input, counted in UTF-8 bytes, which no summary model's tokenizer exceeds.
    """
    context = deepcopy(prompt)
    if isinstance(context.content, str):
        context.content = fit_text(
            context.content,
            max(budget_tokens // 4, 1),
            utf8_byte_bound,
            notice="\n[The rest of this request is unchanged in the conversation.]",
        )
    return context


def _summary_usage_recorder(
    compaction: _MidTurnCompaction,
    record: AnyRunRecord,
) -> SummaryUsageRecorder | None:
    """Record each summary response under the reply's usage owner, else in the run's own session storage.

    The usage is recorded under the current request's requester, as a compaction before the reply records its own.
    """
    if (owner := get_helper_usage_owner()) is not None:
        return scope_usage_recorder(owner.storage_factory, owner.session_id, initial_session=owner.initial_session)
    storage = compaction.storage.store if compaction.storage is not None else None
    if storage is None or not record.session_id:
        logger.warning("Mid-turn summary usage has no storage owner", run_id=record.run_id)
        return None
    return scope_usage_recorder(
        storage,
        record.session_id,
        # The run's own session row may not exist yet while its first turn is still running.
        initial_session=new_scope_session(session_id=record.session_id, scope=compaction.scope),
    )


def _rewritten_messages(messages: Sequence[Message], layout: _Layout, summary_message: Message) -> list[Message]:
    """Build the rewritten request without mutating any messages."""
    return [*messages[: layout.leading], *layout.before_summary, summary_message, *layout.after_summary]


def _apply_rewrite(
    messages: list[Message],
    rewritten: list[Message],
    layout: _Layout,
    record: AnyRunRecord,
    *,
    mark_stem: bool,
) -> None:
    """Apply a prepared rewrite to live ``messages`` and ``record`` after validation/commit succeeds."""
    if mark_stem:
        for message in layout.before_summary:
            mark_summary_follows(message)
    messages[:] = rewritten
    carry_request_usage(record, layout.folded)


__all__ = ["mid_turn_compaction_hook", "without_run_usage"]
