"""AI integration module for MindRoom agents and memory management."""

from __future__ import annotations

import asyncio
from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from mindroom.agent_cli.cli_shell_agent import bind_standard_cli
from mindroom.agent_cli.events import stream_cli_events
from mindroom.agent_cli.lifetime import cli_control_calls, current_cli_lifetime
from mindroom.agent_cli.minimal_agent import minimal_attempt, minimal_context_documents, minimal_turn, presented_build
from mindroom.agent_cli.session import reload_stop_text
from mindroom.agent_loop.build import prompt_for_turn, tool_owners_by_agent
from mindroom.agent_loop.model_loop import ModelCallBudget
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_loop.tools import PreparedTools
from mindroom.agent_run_context import append_knowledge_availability_enrichment
from mindroom.agents import agent_build_can_overlap_file_memory, create_agent
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_run_metadata import (
    build_ai_run_metadata_content,
    build_prepared_history_metadata_content,
    model_payload,
    prepared_context_tokens_from_metadata,
)
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE, reply_ended_for_follow_up
from mindroom.approval.receipt_readers import add_approval_receipt_reader
from mindroom.approval.resume import resume_from_session
from mindroom.approval.tool_owners import validate_approval_tool_owners
from mindroom.config.models import split_model_reference
from mindroom.config.resolution import entity_timezone
from mindroom.constants import CLAUDE_CODE_PARKED_TTL_SECONDS
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.execution import (
    answered_delegation_calls,
    delegation_call_job,
    drive_delegation_stream,
    resume_from_approval,
)
from mindroom.delegation.fork_policy import FORK_POLICY, executed_fork_policy, validate_fork_policy
from mindroom.delegation.lifecycle import (
    child_terminal_answer,
    child_tool_runtime_context,
    note_child_run_id,
    observe_child_event,
    reauthorize_child,
    reload_stopped_child_result,
    running_child_run,
)
from mindroom.delegation.state import DelegationExecutor, child_execution_identity
from mindroom.entity_resolution import entity_identity_registry
from mindroom.error_handling import empty_response_error_info, log_reply_error, model_error_labels
from mindroom.execution_preparation import (
    prepare_execution_context,
    prepared_history_with_scheduled_limit,
    transient_turn_messages,
)
from mindroom.failure_text import failure_text
from mindroom.goal_mode import START_GOAL_TOOL_OFFER, is_goal_start
from mindroom.history.interrupted_replay import TurnInput, stored_turn_input
from mindroom.history.mid_turn_compaction import without_run_usage
from mindroom.history.native import restore_native_history, with_native_history
from mindroom.history.replay import compaction_marker, configured_replay_plan
from mindroom.history.runtime import note_prepared_history_timing
from mindroom.history.session_context import ScopeSessionContext, load_scope_session
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.history.types import HistoryScope, PreparedHistoryState
from mindroom.hooks.enrichment import render_enrichment_block, render_system_enrichment_block
from mindroom.knowledge.utils import resolve_agent_knowledge_access_async
from mindroom.llm.events import RunFinished, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import Message, is_parent_steering_message, render_transient_context, wake_prompt_event
from mindroom.llm.prompt_cache import PromptCachePolicy
from mindroom.llm.provider import ReasoningDelta, ReasoningReset, TextDelta
from mindroom.llm.request_context import RequestAttribution, bind_llm_request_log_context
from mindroom.llm.runs import EMPTY_PROVIDER_CALLS, RunRecord, RunStatus
from mindroom.logging_config import get_logger
from mindroom.loop_hooks import HookTurn, agent_loop_hooks, offered_tool_output_version
from mindroom.memory.entrypoint_snapshots import ConversationRef, entrypoint_snapshot_path
from mindroom.memory.functions import (
    MemoryPromptParts,
    build_memory_prompt_parts,
    conversation_entrypoint_preamble,
    memory_capabilities,
    prompt_memory_overlap,
)
from mindroom.memory.prompting import strip_user_turn_time_prefix
from mindroom.metadata_merge import deep_merge_metadata
from mindroom.owner_run_options import (
    NO_OWNER_EFFECTS,
    OwnerRunOption,
    resolve_owner_run,
    restore_owner_run,
    resume_owner_run,
)
from mindroom.pre_model_preparation import build_agent_off_loop, prepare_prompt_branches
from mindroom.providers import registry as provider_registry
from mindroom.providers.login_notices import FallbackLoginCapture
from mindroom.providers.names import ROUTE_PROVIDERS
from mindroom.providers.pipeline.prompt_hold import prompt_hold_path
from mindroom.redaction import redact_sensitive_text
from mindroom.response_turn import (
    AttemptResolved,
    CompletedAttempt,
    HandledAttempt,
    PausedRun,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnAdapter,
    TurnContinuationRunState,
    TurnPartialSnapshot,
    TurnResume,
    TurnSinks,
    build_llm_request_log_context,
    build_matrix_run_metadata,
    collect_streamed_response_content,
    completed_attempt_followup,
    discard_empty_reply_messages,
    is_empty_reply,
    own_approved_calls,
    pause_without_approval_error,
    paused_attempt_from_response,
    pending_approval_requirements,
    publish_error_run_metadata,
    replays_as_turn,
    skip_unapproved_attempt,
    stream_response_turn,
    stream_with_llm_request_log_context,
)
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY, GOAL_START_INVOCATION_METADATA_KEY
from mindroom.run_storage import (
    RunStorage,
    TerminalRecord,
    bind_turn_session,
    persist_into,
    without_terminal_record,
)
from mindroom.timing import DispatchPipelineTiming, emit_timing_event, timed, timed_block, timing_scope
from mindroom.tool_jobs.execution import offered_definitions
from mindroom.tool_jobs.notices import turn_start_job_context_messages
from mindroom.tool_jobs.settings import background_tool_jobs_enabled
from mindroom.tool_system.agent_tool_calls import cli_dispatch_scope
from mindroom.tool_system.context_bound_streams import closing_async_stream, context_bound_async_stream
from mindroom.tool_system.context_scope import get_tool_runtime_context, turn_disallows_tools
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    FailedReply,
    StreamingToolTracker,
    StructuredStreamChunk,
    append_stream_text,
    strip_matching_visible_tool_markers,
    with_stored_calls,
)
from mindroom.tool_system.runtime_context import current_plugins, detached_tool_scope, tool_runtime_context
from mindroom.turn_continuation import TURN_CONTINUATION_LIMIT
from mindroom.turn_model import ModelScope, TurnModel, resolve_turn_model
from mindroom.turn_restrictions import restamp_derived_turn_restrictions
from mindroom.usage.turn import with_prior_usage

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mindroom.agent_cli.turn import ContextDocument
    from mindroom.agent_loop.build import AgentBuild, InlineToolApproval
    from mindroom.agent_loop.model_loop import LoopHooks, LoopState, LoopStopReason, TurnLoopControl, TurnProgressHook
    from mindroom.agent_loop.spec import AgentSpec
    from mindroom.approval.resume import ResumeDecisions
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationChild
    from mindroom.event_journal.approval_calls import ApprovalCall
    from mindroom.execution_preparation import PreparedExecutionContext
    from mindroom.history.tool_output_lookup import ToolOutputReader
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.history.types import MidTurnCompactionRequest
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelProvider, ModelRequest, ModelSelected
    from mindroom.llm.runs import AnyRunRecord, ProviderCalls, ToolExecution
    from mindroom.llm.usage import Decoded
    from mindroom.owner_run_options import OwnerRunEffects
    from mindroom.reply_ai_run_progress import ReplyAiRunProgress
    from mindroom.response_turn import TurnRunState
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

logger = get_logger(__name__)

__all__ = [
    "AIStreamChunk",
    "TurnResult",
    "ai_response",
    "build_turn_agent",
    "run_delegated_child_response",
    "stream_agent_response",
]
AIStreamChunk = (
    TextDelta
    | ReasoningDelta
    | ReasoningReset
    | ToolStarted
    | ToolProgress
    | ToolCompleted
    | RunFinished
    | FailedReply
    | StructuredStreamChunk
)


def _compose_current_turn_prompt(
    *,
    raw_prompt: str,
    model_prompt: str | None,
) -> str:
    """Build the current-turn user message, which holds no transient context."""
    prompt_chunks: list[str] = []
    if raw_prompt:
        prompt_chunks.append(raw_prompt)
    model_prompt_tail = _model_prompt_tail_after_raw_prompt(raw_prompt=raw_prompt, model_prompt=model_prompt)
    if model_prompt_tail:
        prompt_chunks.append(model_prompt_tail)

    return "\n\n".join(prompt_chunks)


def _model_prompt_tail_after_raw_prompt(*, raw_prompt: str, model_prompt: str | None) -> str:
    """Return model-only additions after the raw user prompt prefix."""
    if not model_prompt:
        return ""
    model_prompt_tail = strip_user_turn_time_prefix(model_prompt)
    normalized_raw_prompt = raw_prompt.strip()
    normalized_model_prompt_tail = model_prompt_tail.strip()
    if raw_prompt and normalized_model_prompt_tail == normalized_raw_prompt:
        return ""
    if raw_prompt and normalized_model_prompt_tail.startswith(f"{normalized_raw_prompt}\n\n"):
        return normalized_model_prompt_tail[len(normalized_raw_prompt) + 2 :].lstrip()
    return model_prompt_tail


def _initial_agent_continuation(ctx: ResponseTurnContext) -> TurnContinuationRunState:
    """Build the initial continuation state for one agent response turn."""
    return TurnContinuationRunState.initial(
        prompt=ctx.prompt,
        model_prompt=ctx.model_prompt,
        current_timestamp_ms=ctx.current_timestamp_ms,
        current_prompt_is_structured=ctx.current_prompt_is_structured,
        current_event_id=ctx.reply_to_event_id,
        run_id=ctx.run_id,
        owner_run=ctx.owner_run,
        continuation_model_prompt_tail=_model_prompt_tail_after_raw_prompt(
            raw_prompt=ctx.prompt,
            model_prompt=ctx.model_prompt,
        ),
    )


type _RunStart = Callable[
    [_TurnRunContinuation, _AgentAttempt, RunContext],
    Awaitable[tuple[AsyncIterator[RunEvent], Sequence[ApprovalCall] | None]],
]


@dataclass(frozen=True)
class _PreparedAgentRun:
    """The request and history a prepared attempt uses, and where its stream starts."""

    build: AgentBuild
    spec: AgentSpec
    runtime_model_name: str
    prepared_history: PreparedHistoryState
    turn_input: TurnInput
    prompt_id: str | None
    prompt_text: str
    request_template: ModelRequest
    cli_context: Mapping[str, ContextDocument]
    memory_copy: Path | None
    checkpoints: bool
    start: _RunStart
    run_input: list[Message] = field(default_factory=list)
    before_persist: Callable[[AnyRunRecord], Awaitable[None]] | None = None


@dataclass(frozen=True)
class _AgentAttempt:
    """Inputs and identity for one agent run attempt, and the partial output it has shown."""

    run_input: list[Message]
    run_id: str
    stream_state: _StreamingAttemptState
    # The metadata its run's record stores, including prior attempts' usage and workflow attribution when present.
    metadata: dict[str, Any] | None
    prior_provider_calls: Decoded[ProviderCalls] = EMPTY_PROVIDER_CALLS

    def preflight_record(self) -> RunRecord:
        """Expose carried usage without claiming this attempt sent a request."""
        return RunRecord(run_id=self.run_id, metadata=self.metadata, prior_provider_calls=self.prior_provider_calls)

    def partial_snapshot(self) -> TurnPartialSnapshot:
        """Return what an interruption records of this attempt: its partial output, its run id, and its run's input.

        The input is the one the run stored, once it stored a record.
        """
        state = self.stream_state
        record = state.terminal.record
        if record is None and not state.snapshot_ready:
            return TurnPartialSnapshot()
        return TurnPartialSnapshot(
            assistant_text=state.assistant_text,
            completed_tools=tuple(state.completed_tools),
            interrupted_tools=tuple(pending.trace_entry for pending in state.pending_tools),
            attempt_run_id=self.run_id,
            turn_input=stored_turn_input(record.messages) if record is not None else None,
        )


_render_system_enrichment_context = timed("system_prompt_assembly.system_enrichment_render")(
    render_system_enrichment_block,
)


@dataclass
class _StreamingAttemptState:
    assistant_text: str = ""
    separate_next_text: bool = False
    observed_tool_calls: int = 0
    tool_tracker: StreamingToolTracker = field(default_factory=StreamingToolTracker)
    terminal: TerminalRecord[RunRecord] = field(default_factory=partial(TerminalRecord, RunRecord))
    finished: bool = False
    # Until a continued run passes on an event, its paused row stays its record.
    snapshot_ready: bool = True
    streamed_text: bool = False
    error: Exception | None = None
    login_fallback: FallbackLoginCapture = field(default_factory=FallbackLoginCapture)

    @property
    def pending_tools(self) -> list[Any]:
        return self.tool_tracker.pending_tools

    @property
    def completed_tools(self) -> list[ToolTraceEntry]:
        return self.tool_tracker.completed_tools


def _agent_turn_adapter(
    *,
    agent_name: str,
    user_message: str,
    session_id: str,
    runtime_paths: RuntimePaths,
    config: Config,
    execution_identity: ToolExecutionIdentity | None,
    run_attempt: Callable[
        [TurnRunState, TurnContinuationRunState],
        AsyncIterator[AIStreamChunk | AttemptResolved],
    ],
    error_text: Callable[[Exception], str],
) -> TurnAdapter[AIStreamChunk]:
    """Return the turn driver's adapter for one agent response: its scope, its attempts, and its error reply."""

    def _load_scope() -> ScopeSessionContext:
        return load_scope_session(
            scope=HistoryScope(kind="agent", scope_id=agent_name),
            session_id=session_id,
            runtime_paths=runtime_paths,
            config=config,
            execution_identity=execution_identity,
        )

    return TurnAdapter[AIStreamChunk](
        load_scope=_load_scope,
        run_attempt=run_attempt,
        make_text_chunk=lambda text: TextDelta(text) if text else StructuredStreamChunk("", terminal_only=True),
        user_message=user_message,
        unexpected_error_text=error_text,
    )


@dataclass(frozen=True)
class _AgentRunContext:
    """Prepared state shared by one top-level agent response lifecycle."""

    # The attempt's turn: its prompt, model, and enrichment as this attempt runs them.
    turn: ResponseTurnContext
    # turn.session_id narrowed to non-None once at the entry boundary; read
    # this field, not turn.session_id, wherever a str is required.
    session_id: str
    prepared_run: _PreparedAgentRun
    owner_effects: OwnerRunEffects
    metadata: dict[str, Any] | None
    config: Config
    runtime_paths: RuntimePaths
    # The turn's record, where the run's mid-turn compaction notes the calls a fold summarized.
    turn_recorder: TurnRecorder
    model_call_budget: ModelCallBudget | None = None
    loop_control: TurnLoopControl | None = None

    @property
    def agent_name(self) -> str:
        """Return the agent name; agent turns label the context with it."""
        return self.turn.entity_label


def _agent_model_labels(
    config: Config,
    model_name: str | None,
    record: AnyRunRecord | None = None,
    *,
    active_model: Mapping[str, str] | None = None,
    fallback_model_name: str | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(model_label, provider)`` for an agent failure from the run record or active/configured model."""
    resolved_name = (record.model_name if record is not None and record.model_name else None) or model_name
    if resolved_name is not None:
        return model_error_labels(
            model_payload(
                config,
                resolved_name,
                model_id=record.model if record is not None else None,
                provider=record.model_provider if record is not None else None,
            ),
        )
    if active_model:
        return model_error_labels(active_model)
    if fallback_model_name is not None:
        return model_error_labels(model_payload(config, fallback_model_name))
    return None, None


def _attempt_run_metadata_builder(
    run_context: _AgentRunContext,
    record: AnyRunRecord,
    status: RunStatus,
    *,
    error_info: Mapping[str, Any] | None = None,
) -> Callable[[], dict[str, Any]]:
    """Return how to render this attempt if it ends the turn."""
    prepared = run_context.prepared_run
    return partial(
        build_ai_run_metadata_content,
        run_context.config,
        record,
        model_name=prepared.runtime_model_name,
        session_id=run_context.session_id,
        status=status,
        prepared_history=prepared.prepared_history,
        error_info=error_info,
        ended_for_follow_up=reply_ended_for_follow_up(),
    )


def _track_stream_tool_started(state: _StreamingAttemptState, event: ToolStarted) -> bool:
    """Record a started tool call's trace; return False for a call the stream already announced."""
    _, trace_entry = state.tool_tracker.start(event.call, origin=event.origin)
    if trace_entry is None:
        return False
    state.observed_tool_calls += 1
    return True


def _materialize_paused_agent_tool_events(
    state: _StreamingAttemptState,
    tools: Sequence[ToolExecution],
) -> tuple[ToolStarted, ...]:
    """Return the tool-start events of paused calls the stream has not announced yet."""
    events = (ToolStarted(tool.call) for tool in tools)
    return tuple(event for event in events if _track_stream_tool_started(state, event))


def _stream_completed_without_visible_output(state: _StreamingAttemptState, record: AnyRunRecord) -> bool:
    visible_text = state.assistant_text.strip() or (record.content or "").strip()
    return not visible_text and state.observed_tool_calls == 0


def _is_empty_reply(state: _StreamingAttemptState, record: AnyRunRecord) -> bool:
    """Whether the attempt's run is an empty reply (``is_empty_reply``) whose stream showed no text either.

    A provider's final message can hold less than it streamed, and the user saw what streamed. A run whose events reach
    the attempt directly hands its record to its persist callback once they have passed the attempt, so the store
    reads what the resolution reads; a queue between the run and the attempt, such as the agent CLI's merged stream or
    the delegation driver's continuation stream, can still hold the last of them, and then the record's content, which
    holds every text an adapter finished with, decides.
    """
    return is_empty_reply(record) and _stream_completed_without_visible_output(state, record)


def _attempt_request_log_context(run_context: _AgentRunContext) -> dict[str, object]:
    """Build request-log context for the exact prompt used by one provider attempt."""
    ctx = run_context.turn
    return build_llm_request_log_context(
        RequestAttribution(
            agent_id=ctx.entity_label,
            session_id=run_context.session_id,
            room_id=ctx.room_id,
            thread_id=ctx.thread_id,
            reply_to_event_id=ctx.reply_to_event_id,
            requester_id=ctx.requester_id,
            correlation_id=ctx.correlation_id,
        ),
        prompt=ctx.prompt,
        model_prompt=ctx.model_prompt,
        full_prompt=run_context.prepared_run.prompt_text,
        metadata=run_context.metadata,
    )


def _attempt_tool_executions(record: AnyRunRecord | None, paused: PausedRun | None) -> tuple[ToolExecution, ...]:
    """Return this attempt's calls. A resume updates the waiting slots and appends new calls."""
    tools = record.tools or () if record is not None else ()
    if paused is None:
        return tuple(tools)
    earlier = paused.record.tools or ()
    return tuple(tool for index, tool in enumerate(tools) if index >= len(earlier) or earlier[index].is_paused)


def _before_persist_attempt(
    run: TurnRunState,
    run_context: _AgentRunContext,
    continuation: TurnContinuationRunState,
    state: _StreamingAttemptState,
    record: AnyRunRecord,
) -> None:
    """Decide whether this terminal record is a stopped turn before taking its persistence snapshot."""
    control = run_context.loop_control
    budget = run.model_call_budget
    if record.status is not RunStatus.completed or record.parent_run_id is not None:
        if record.status is RunStatus.error and record.parent_run_id is None and control is not None:
            control.settle()
        return
    if budget is None and control is None:
        return

    controls = cli_control_calls(record.run_id)
    stopped = reload_stop_text(controls)
    is_empty = not stopped and _is_empty_reply(state, record)
    followup = completed_attempt_followup(
        run_context.turn,
        run,
        continuation,
        is_empty=is_empty,
        tool_executions=_attempt_tool_executions(record, run.paused),
        control_calls=controls,
        goal_started=_approved_goal_started(run_context, record),
    )
    if control is not None:
        if followup.retry_empty:
            # The retry will not replay this run. Keep the delivered steering as ordinary request input.
            run.retry_messages = tuple(
                message
                for message in record.messages
                if not message.from_history and is_parent_steering_message(message)
            )
        elif not followup.will_continue:
            control.settle()
    if is_empty and budget is not None and budget.stops_response:
        discard_empty_reply_messages(record)


def _approved_goal_started(run_context: _AgentRunContext, record: AnyRunRecord) -> bool:
    """A goal proposal starts when its invocation becomes the stored owner."""
    return (
        (owner := restore_owner_run(record)) is not None
        and owner.option is OwnerRunOption.GOAL
        and owner.invocation == run_context.turn.goal_start_invocation
    )


def _begin_attempt(
    run: TurnRunState,
    run_context: _AgentRunContext,
    continuation: TurnContinuationRunState,
    *,
    stream_state: _StreamingAttemptState,
) -> tuple[RunStorage, _AgentAttempt]:
    """Record one prepared attempt on the turn's run state, and return where it is stored and its request."""
    prepared = run_context.prepared_run
    run.run_metadata = run_context.metadata
    run.turn_input = prepared.turn_input
    storage = bind_turn_session(
        run,
        replays=lambda record: replays_as_turn(
            run_context.turn,
            record,
            is_empty=_is_empty_reply(stream_state, record)
            and (run.model_call_budget is None or not run.model_call_budget.stops_response),
        ),
        usage_kind=run_context.turn.usage_kind,
    )
    budget = run.model_call_budget
    settles_limits = run_context.loop_control is not None or (budget is not None and budget.limit is not None)
    if prepared.before_persist is not None or settles_limits:

        async def before_persist(record: AnyRunRecord) -> None:
            if prepared.before_persist is not None:
                await prepared.before_persist(record)
            if settles_limits:
                _before_persist_attempt(run, run_context, continuation, stream_state, record)

        storage = replace(storage, before_persist=before_persist)
    metadata = with_prior_usage(run_context.metadata, run.prior_usage)
    if (workflow_run_id := run_context.turn.workflow_run_id) is not None:
        metadata = {**(metadata or {}), "workflow_run_id": workflow_run_id}
    attempt = run.attempt = _AgentAttempt(
        run_input=prepared.run_input,
        run_id=continuation.active_run_id or str(uuid4()),
        stream_state=stream_state,
        metadata=metadata,
        prior_provider_calls=run.prior_provider_calls,
    )
    return storage, attempt


def _prepare_live_ai_run_hook(
    live_ai_run: ReplyAiRunProgress | None,
    *,
    config: Config,
    prepared: _PreparedAgentRun,
    preflight: RunRecord | None,
) -> TurnProgressHook | None:
    """Seed pre-flight provisional metadata and return the loop hook that updates it as requests settle."""
    if live_ai_run is None:
        return None
    if preflight is not None:
        live_ai_run.set_prepared_context(config, prepared.runtime_model_name, prepared.prepared_history, preflight)

    def _note_usage(loop_state: LoopState) -> None:
        live_ai_run.update_from_run(
            config,
            model_name=prepared.runtime_model_name,
            record=loop_state.record,
            messages=loop_state.messages,
            prepared_history=prepared.prepared_history,
        )

    return _note_usage


def _agent_loop_hooks(
    run_context: _AgentRunContext,
    storage: RunStorage,
    *,
    on_usage_updated: TurnProgressHook | None = None,
    on_login_fallback: Callable[[ModelSelected], None] | None = None,
) -> LoopHooks:
    """Return the hooks of one agent run: the turn's gate, lifecycle, recorder, and skill capture around the shared set.

    A fold appends a summary row to the scope only when this request replays the scope's stored history; a turn
    that carries none (a scheduled turn whose budget disabled replay) keeps its summary as a message of its own run.
    """
    ctx = run_context.turn
    prepared = run_context.prepared_run
    return agent_loop_hooks(
        prepared.build,
        HookTurn(
            config=run_context.config,
            runtime_paths=run_context.runtime_paths,
            model_name=prepared.runtime_model_name,
            storage=storage,
            replay_plan=prepared.prepared_history.replay_plan,
            prompt_id=prepared.prompt_id,
            lifecycle=ctx.compaction_lifecycle,
            turn_recorder=run_context.turn_recorder,
            checkpoints=prepared.checkpoints,
            memory_copy=prepared.memory_copy,
            history_inputs=prepared.prepared_history.resolved_inputs,
            allow_tool_output_pruning=prepared.prepared_history.allow_tool_output_pruning,
            pruned_tool_output_version=prepared.prepared_history.pruned_tool_output_version,
            on_usage_updated=on_usage_updated,
            on_login_fallback=on_login_fallback if ctx.delegation_depth == 0 else None,
            execution_identity=ctx.execution_identity,
            continue_after_text=run_context.owner_effects.continue_after_text,
            model_call_budget=run_context.model_call_budget,
            loop_control=run_context.loop_control,
        ),
        participation=ctx.participation,
        # Delegated children and silent helper turns do not own their own reply.
        steering=ctx.delegation_depth == 0 and ctx.usage_kind is None,
    )


async def _start_agent_run(
    run_context: _AgentRunContext,
    attempt: _AgentAttempt,
    *,
    storage: RunStorage,
    terminal: TerminalRecord[RunRecord],
    include_folded_tool_outputs: bool,
    on_usage_updated: TurnProgressHook | None = None,
    on_login_fallback: Callable[[ModelSelected], None] | None = None,
) -> AsyncIterator[RunEvent]:
    """Run one attempt on the agent loop, storing its terminal record where the turn's scope stores.

    A run that pauses on delegations is driven on: its children run, and the run continues with their results
    through ``_TurnRunContinuation`` until it completes or waits for an approval. An agent whose shell reaches its
    other tools through `mindroom-agent` binds this attempt's CLI first; a minimal turn then offers only Bash, and
    the hidden calls' tool events join the run's own.
    """
    prepared = run_context.prepared_run
    build = prepared.build
    lifetime = current_cli_lifetime()
    if lifetime is not None and lifetime.owner is not None and lifetime.owner.approval_waited:
        include_folded_tool_outputs = False
    run = RunContext(
        run_id=attempt.run_id,
        user_id=run_context.turn.requester_id,
        metadata=attempt.metadata,
        session=storage.session,
        model_name=prepared.runtime_model_name,
        tool_output_reader=bind_tool_output_reader(
            storage,
            include_folded=include_folded_tool_outputs,
            replay_plan=prepared.prepared_history.replay_plan,
        ),
    )
    spec = prepared.spec
    hooks = _agent_loop_hooks(
        run_context,
        storage,
        on_usage_updated=on_usage_updated,
        on_login_fallback=on_login_fallback,
    )
    vision = run_context.turn.live_vision
    if vision is not None and prepared.runtime_model_name == run_context.turn.active_model_name:
        hooks = replace(hooks, live_vision=vision)
    minimal = build.surface.mode == "minimal"
    cli = not turn_disallows_tools() and (minimal or build.surface.cli_shell)
    if cli and minimal:
        spec, hooks = await minimal_attempt(
            build,
            spec,
            hooks,
            run=run,
            storage=storage,
            response_context=run_context.turn,
            context_documents=prepared.cli_context,
            run_child=run_delegated_child_response,
            delegation_depth=run_context.turn.delegation_depth,
            refresh_scheduler=run_context.turn.refresh_scheduler,
        )
    elif cli:
        await bind_standard_cli(
            build,
            run=run,
            storage=storage,
            response_context=run_context.turn,
            delegation_depth=run_context.turn.delegation_depth,
            refresh_scheduler=run_context.turn.refresh_scheduler,
        )
    continuation = _TurnRunContinuation(
        run_context,
        spec=spec,
        hooks=hooks,
        storage=storage,
        terminal=terminal,
        compaction_requests=run.compaction_requests,
        tool_output_reader=run.tool_output_reader,
    )
    events, driver_calls = await prepared.start(continuation, attempt, run)
    driven = drive_delegation_stream(
        events,
        record_type=RunRecord,
        continue_parent=continuation,
        approval_calls=driver_calls,
        agent_name=run_context.agent_name,
        run_child=run_delegated_child_response,
        config=run_context.config,
        runtime_paths=run_context.runtime_paths,
        execution_identity=run_context.turn.execution_identity,
        delegation_depth=run_context.turn.delegation_depth,
        refresh_scheduler=run_context.turn.refresh_scheduler,
    )
    if cli:
        driven = stream_cli_events(driven)
    async with closing_async_stream(driven):
        async for event in driven:
            yield event


@dataclass(frozen=True)
class _TurnRunContinuation:
    """Continues one attempt's paused run with its delegations' results, as the spec and hooks it ran with.

    The run keeps its hooks for its whole life, so per-run hook state, such as the output-limit count or a failed
    compaction's stop, carries across its continuations. The resume replays the scope's history as the attempt did
    and reuses the paused run's stored system messages.
    """

    run_context: _AgentRunContext
    spec: AgentSpec
    hooks: LoopHooks
    storage: RunStorage
    terminal: TerminalRecord[RunRecord]
    compaction_requests: dict[HistoryScope, MidTurnCompactionRequest] | None = None
    tool_output_reader: ToolOutputReader | None = None

    def events(self, paused: RunRecord, decisions: ResumeDecisions) -> AsyncIterator[RunEvent]:
        """Resume ``paused`` with ``decisions``; the stream ends as ``resume_from_session``'s does."""
        prepared = self.run_context.prepared_run
        if decisions.approved or decisions.denied:
            add_approval_receipt_reader(paused.run_id)
        return resume_from_session(
            self.spec,
            paused,
            decisions,
            storage=self.storage,
            settings=prepared.build.history_settings,
            plan=prepared.prepared_history.replay_plan,
            user_id=self.run_context.turn.requester_id,
            model_name=prepared.runtime_model_name,
            hooks=self.hooks,
            persist=persist_into(self.terminal, self.storage),
            request_template=prepared.request_template,
            compaction_requests=self.compaction_requests,
            tool_output_reader=self.tool_output_reader,
        )


async def _start_fresh_attempt(
    continuation: _TurnRunContinuation,
    attempt: _AgentAttempt,
    run: RunContext,
) -> tuple[AsyncIterator[RunEvent], None]:
    return run_agent(
        continuation.spec,
        attempt.run_input,
        ctx=run,
        hooks=continuation.hooks,
        persist=persist_into(continuation.terminal, continuation.storage),
        request_template=continuation.run_context.prepared_run.request_template,
        metadata=run.metadata,
        prior_provider_calls=attempt.prior_provider_calls,
    ), None


def _assert_agent_target(agent_name: str, config: Config) -> None:
    """Reject configured team names in the agent-only AI helper path."""
    if agent_name in config.teams:
        msg = (
            f"'{agent_name}' is a configured team, not an agent. "
            "Use the explicit team execution helpers or the OpenAI-compatible model "
            f"'team/{agent_name}' instead."
        )
        raise ValueError(msg)


def _turn_session_id(ctx: ResponseTurnContext) -> str:
    """Return the session id required by an agent response turn."""
    if not ctx.session_id:
        msg = "agent response turns require ResponseTurnContext.session_id"
        raise ValueError(msg)
    return ctx.session_id


@contextmanager
def _agent_response_scope(ctx: ResponseTurnContext, config: Config) -> Iterator[None]:
    """Bind the agent policy and timing scope only during stream pulls and close."""
    with agent_ai_policy_scope(config, ctx.entity_label):
        scope = ctx.reply_to_event_id or ctx.run_id or ctx.session_id
        if scope is None:
            yield
            return
        token = timing_scope.set(scope[:20])
        try:
            yield
        finally:
            timing_scope.reset(token)


def _mark_pipeline_timing(pipeline_timing: DispatchPipelineTiming | None, label: str) -> None:
    """Record one dispatch timing mark when turn-level timing is available."""
    if pipeline_timing is not None:
        pipeline_timing.mark(label)


def _turn_system_messages(build: AgentBuild, ctx: ResponseTurnContext, session_preamble: str) -> tuple[Message, ...]:
    """Render the turn's system messages: the build's prompt, the memory preamble, and the turn's system enrichment."""
    return prompt_for_turn(
        build,
        session_preamble,
        _render_system_enrichment_context(ctx.system_enrichment_items) if ctx.system_enrichment_items else "",
        meter_enabled=True,
    )


def _memory_conversation(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    scope_context: ScopeSessionContext | None,
    *,
    provider: ModelProvider,
) -> ConversationRef | None:
    """Name the conversation whose cached system prompt the turn's inlined MEMORY.md should keep unchanged.

    Only stable entrypoints can be kept. An authored persona recalls no memory, a minimal agent reads its memory on
    demand rather than in its system prompt, and a replay limit, configured or scheduled, moves the history after the
    system prompt every turn and can drop the agent's own memory writes, so none of them has a cache to keep.
    Without automatic compaction, fitting a long conversation into the context window is such a limit. Nor has a turn
    that stores no run (``usage_kind``), as its later turns replay none of its memory writes.
    The copy lies beside the conversation's database, so in a private agent's own state root.
    """
    policy = provider.capabilities.prompt_cache
    identity = provider.identity
    if policy is None and identity.provider in {"claude_code", ROUTE_PROVIDERS["claude_code"]}:
        # A stable system prompt can continue the live CLI process, even though the route cannot fork a prompt cache.
        policy = PromptCachePolicy(warm_ttl_seconds=240.0, cold_ttl_seconds=CLAUDE_CODE_PARKED_TTL_SECONDS)
    if (
        policy is None
        or _skips_turn_memory(ctx)
        or ctx.scheduled_history_budget is not None
        or ctx.usage_kind is not None
        or scope_context is None
    ):
        return None
    entity = config.resolve_scope(ctx.entity_label)
    settings = entity.history_settings
    if (
        not settings.replays_whole_history
        or not settings.automatic_compaction
        or not memory_capabilities(ctx.entity_label, config, runtime_paths).supports_entrypoint_context
    ):
        return None
    session = scope_context.session
    compaction = compaction_marker(session) if session is not None else (None, None)
    return ConversationRef(
        compaction,
        entrypoint_snapshot_path(scope_context.storage.path, scope_context.session_id),
        cache_policy=policy,
        route_key=provider.cache_route_key,
    )


def _with_prompt_hold(
    ctx: ResponseTurnContext,
    build: AgentBuild,
    scope_context: ScopeSessionContext | None,
) -> AgentBuild:
    """Return ``build`` with its requests naming the file that holds the system prompt of the turn's conversation.

    So history is sized as each request is sent (``providers/pipeline/prompt_hold.py``). Only a route proven to take
    a system prompt update holds one, and neither an authored persona, a minimal agent, nor a turn that stores no run
    (``usage_kind``), which no later turn replays. The file lies in the state root of the conversation's database.
    """
    if (
        ctx.worker_sandbox is not None
        or ctx.persona is not None
        or ctx.agent_mode == "minimal"
        or ctx.usage_kind is not None
        or scope_context is None
        or not build.spec.model.capabilities.system_updates
    ):
        return build
    path = prompt_hold_path(scope_context.storage.path, scope_context.session_id)
    return replace(build, request_template=replace(build.request_template, prompt_hold=path))


def _skips_turn_memory(ctx: ResponseTurnContext) -> bool:
    return ctx.worker_sandbox is not None or ctx.persona is not None or ctx.agent_mode == "minimal"


async def _prepare_turn_memory(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation: ConversationRef | None,
) -> MemoryPromptParts:
    """Recall memories for a configured agent turn; personas and minimal turns recall none automatically."""
    if _skips_turn_memory(ctx):
        return MemoryPromptParts()
    return await build_memory_prompt_parts(
        ctx.prompt,
        ctx.entity_label,
        config,
        runtime_paths,
        execution_identity=ctx.execution_identity,
        conversation=conversation,
    )


async def _system_messages_after_compaction(
    system_messages: tuple[Message, ...],
    build: AgentBuild,
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    scope_context: ScopeSessionContext | None,
    conversation: ConversationRef | None,
) -> tuple[Message, ...]:
    """Render the system messages again with the current MEMORY.md when this turn's history preparation compacted.

    That compaction already changes the request after the system prompt, so reloading here costs nothing, while
    waiting for the next turn would make it miss the cache on the whole compacted history.
    """
    compacted = _memory_conversation(ctx, config, runtime_paths, scope_context, provider=build.spec.model)
    if compacted is None or compacted == conversation:
        return system_messages
    fresh = await conversation_entrypoint_preamble(
        ctx.entity_label,
        config,
        runtime_paths,
        ctx.execution_identity,
        conversation=compacted,
    )
    return _turn_system_messages(build, ctx, fresh)


async def _turn_model_and_provider(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    on_model_resolved: Callable[[str], None] | None,
) -> tuple[TurnModel, ModelProvider, AgentBuild | None]:
    """Resolve the turn's model and either reuse a compatible build or construct its provider.

    Both run off the event loop: resolution reads thread and room model overrides from disk (#1260).
    ``on_model_resolved`` hears the model before its provider is built, so a failure from there on names it.
    """
    runtime_model = await asyncio.to_thread(
        resolve_turn_model,
        config,
        runtime_paths,
        ModelScope(
            entity=ctx.entity_label,
            room_id=ctx.room_id,
            thread_id=ctx.thread_id,
            explicit=ctx.active_model_name,
        ),
        None,
    )
    if on_model_resolved is not None:
        on_model_resolved(runtime_model.model_name)
    # A mismatch falls back to generic create_agent. Voice turns have no thread ID and pass the same
    # explicit model to the cache and the turn.
    reusable_build = ctx.reusable_build
    if reusable_build is not None and reusable_build.model_name in (None, runtime_model.model_name):
        return runtime_model, reusable_build.spec.model, reusable_build
    provider = await provider_registry.abuild_model_provider(
        config,
        runtime_paths,
        runtime_model.model_name,
        execution_identity=ctx.execution_identity,
    )
    return runtime_model, provider, None


def _offered_request(build: AgentBuild) -> ModelRequest:
    """Return the build's request settings with the tools its requests offer, managed calls with their wait budget."""
    offered = PreparedTools(functions=build.spec.model_functions).specs()
    tools = offered_definitions(build.tool_jobs, offered) if build.tool_jobs is not None else offered
    return replace(build.request_template, tools=tools)


def build_turn_agent(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    runtime_model: TurnModel,
    provider: ModelProvider | None = None,
    owner_effects: OwnerRunEffects = NO_OWNER_EFFECTS,
    inline_tool_approval: InlineToolApproval | None = None,
    required_tool_names: tuple[str, ...] = (),
    owns_run_tools: bool = True,
    require_persona_tool_routes: bool = True,
) -> AgentBuild:
    """Build the agent and its tool surface from the response it owns."""
    return create_agent(
        ctx.entity_label,
        config,
        runtime_paths,
        model=runtime_model,
        provider=provider,
        knowledge=ctx.knowledge,
        plugins=current_plugins(config, runtime_paths),
        include_interactive_questions=ctx.include_interactive_questions,
        tool_function_filter=ctx.tool_function_filter,
        execution_identity=ctx.execution_identity,
        delegation_depth=ctx.delegation_depth,
        refresh_scheduler=ctx.refresh_scheduler,
        supports_native_tool_approval=ctx.supports_native_tool_approval,
        inline_tool_approval=inline_tool_approval,
        eager_deferred_tools=ctx.eager_deferred_tools,
        agent_mode=ctx.agent_mode,
        agent_cli_in_shell=ctx.agent_cli_in_shell,
        inline_tools=ctx.inline_tools,
        persona=ctx.persona,
        require_persona_tool_routes=require_persona_tool_routes,
        tool_names=ctx.tool_names,
        worker_sandbox=ctx.worker_sandbox,
        owns_run_tools=owns_run_tools,
        required_tool_names=required_tool_names,
        owner_tool_offers=(
            (START_GOAL_TOOL_OFFER,)
            if ctx.goal_start_invocation is not None and ctx.owner_run is None
            else owner_effects.owner_tool_offers
        ),
        delegation_executor=DelegationExecutor(
            run_child=run_delegated_child_response,
            run_direct_child=partial(
                run_delegated_child_response,
                correlation_id=ctx.correlation_id,
                tool_function_filter=ctx.tool_function_filter,
            ),
            build_job=delegation_call_job,
        ),
    )


@dataclass(frozen=True)
class _PreparedAgentPrompt:
    """The fresh build, rendered prompt, and input planned around it."""

    build: AgentBuild
    spec: AgentSpec
    execution: PreparedExecutionContext
    cli_context: Mapping[str, ContextDocument]
    memory_copy: Path | None


@timed("system_prompt_assembly")
async def _prepare_agent_and_prompt(
    ctx: ResponseTurnContext,
    *,
    runtime_paths: RuntimePaths,
    config: Config,
    scope_context: ScopeSessionContext | None,
    current_event_id: str | None,
    on_model_resolved: Callable[[str], None] | None = None,
    owner_effects: OwnerRunEffects = NO_OWNER_EFFECTS,
    inline_tool_approval: InlineToolApproval | None = None,
) -> _PreparedAgentPrompt:
    """Prepare the agent build, this turn's system messages (stable, then turn), and its request input.

    Returns the prepared run input plus history bookkeeping for one agent turn. ``on_model_resolved`` hears the
    turn's model as soon as it is resolved, before anything is built for it.
    """
    agent_name = ctx.entity_label
    pipeline_timing = ctx.pipeline_timing
    owns_scoped_replay = scope_context is not None and ctx.usage_kind is None

    runtime_model, provider, reusable_build = await _turn_model_and_provider(
        ctx,
        config,
        runtime_paths,
        on_model_resolved,
    )

    def _build_agent() -> tuple[TurnModel, AgentBuild]:
        """Build the agent off the event loop (#1260): it walks workspace scaffolding and reads context files."""
        build = reusable_build
        if build is None:
            build = build_turn_agent(
                ctx,
                config,
                runtime_paths,
                runtime_model=runtime_model,
                provider=provider,
                owner_effects=owner_effects,
                inline_tool_approval=inline_tool_approval,
                owns_run_tools=owns_scoped_replay,
            )
        return runtime_model, _with_prompt_hold(ctx, build, scope_context)

    memory_backend, overlap = prompt_memory_overlap(config, agent_name)
    memory_conversation = _memory_conversation(ctx, config, runtime_paths, scope_context, provider=provider)
    parallel_branches = overlap.is_parallel
    serial_reason: str | None = None
    if overlap.needs_workspace_check and not _skips_turn_memory(ctx):
        parallel_branches = reusable_build is not None or await asyncio.to_thread(
            agent_build_can_overlap_file_memory,
            agent_name,
            config,
            runtime_paths.storage_root,
        )
        if not parallel_branches:
            serial_reason = "default_workspace_scaffold_pending"
    if pipeline_timing is not None:
        pipeline_timing.note(
            prompt_branches_parallel=parallel_branches,
            prompt_branches_memory_backend=memory_backend,
            prompt_branches_serial_reason=serial_reason,
        )
    current_turn_prompt = _compose_current_turn_prompt(raw_prompt=ctx.prompt, model_prompt=ctx.model_prompt)
    if parallel_branches:
        _mark_pipeline_timing(pipeline_timing, "prompt_branches_start")
        with timed_block(
            "system_prompt_assembly.memory_agent_join",
            parallel=True,
            memory_backend=memory_backend,
        ):
            try:
                prompt_parts, runtime_model, build = await prepare_prompt_branches(
                    prepare_memory=partial(
                        _prepare_turn_memory,
                        ctx,
                        config,
                        runtime_paths,
                        memory_conversation,
                    ),
                    build_agent=_build_agent,
                    agent_name=agent_name,
                    pipeline_timing=pipeline_timing,
                )
            finally:
                _mark_pipeline_timing(pipeline_timing, "prompt_branches_ready")
    else:
        _mark_pipeline_timing(pipeline_timing, "memory_prepare_start")
        prompt_parts = await _prepare_turn_memory(
            ctx,
            config,
            runtime_paths,
            memory_conversation,
        )
        _mark_pipeline_timing(pipeline_timing, "memory_prepare_ready")
        _mark_pipeline_timing(pipeline_timing, "agent_build_start")
        runtime_model, build = await build_agent_off_loop(_build_agent, agent_name=agent_name)
        _mark_pipeline_timing(pipeline_timing, "agent_build_ready")

    if build.surface.mode == "minimal":
        minimal = minimal_turn(
            build,
            session_preamble=prompt_parts.session_preamble,
            transient_memory=prompt_parts.transient_turn_context,
            system_enrichment=ctx.system_enrichment_items,
            transient_enrichment=ctx.transient_enrichment_items,
        )
        system_messages, transient_turn_context, cli_context = (
            minimal.system_messages,
            minimal.transient_context,
            minimal.context_documents,
        )
    else:
        system_messages, transient_turn_context, cli_context = (
            _turn_system_messages(build, ctx, prompt_parts.session_preamble),
            render_transient_context(
                (prompt_parts.transient_turn_context, render_enrichment_block(list(ctx.transient_enrichment_items))),
            ),
            {},
        )
    # Outside Matrix the agent answers from no account.
    account = (
        None if ctx.outside_matrix else entity_identity_registry(config, runtime_paths).current_ids.get(agent_name)
    )
    execution = await prepare_execution_context(
        ctx,
        scope_context=scope_context,
        model=build.spec.model,
        runtime_model=runtime_model,
        # Budget the wire tools, but choose the mark from the full surface, including the hidden CLI catalog.
        request_template=_offered_request(presented_build(build) if build.surface.mode == "minimal" else build),
        system_messages=system_messages,
        history_settings=build.history_settings,
        prompt=current_turn_prompt,
        transient_context_messages=(
            *owner_effects.context_messages(),
            *transient_turn_messages(ctx, transient_turn_context),
        ),
        response_sender_id=account.full_id if account is not None else None,
        current_event_id=current_event_id,
        config=config,
        runtime_paths=runtime_paths,
        timezone=entity_timezone(config, agent_name),
        pruned_tool_output_version=offered_tool_output_version(build.spec) if owns_scoped_replay else 1,
    )
    system_messages = await _system_messages_after_compaction(
        system_messages,
        build,
        ctx,
        config,
        runtime_paths,
        scope_context,
        memory_conversation,
    )

    # Routine logs stay content-safe; detailed prompt text is emitted separately only at DEBUG.
    logger.info(
        "Preparing agent and prompt",
        agent=agent_name,
        message_count=len(execution.turn.in_request_order()),
        history_message_count=len(execution.history),
        unseen_event_count=len(execution.unseen_event_ids),
    )
    logger.debug(
        "Prepared agent full prompt",
        agent=agent_name,
        full_prompt=execution.prompt_text,
    )
    return _PreparedAgentPrompt(
        build=build,
        spec=replace(build.spec, system_messages=system_messages),
        execution=execution,
        cli_context=cli_context,
        memory_copy=memory_conversation.snapshot if memory_conversation is not None else None,
    )


async def _prepare_agent_run_context(
    ctx: ResponseTurnContext,
    continuation: TurnContinuationRunState,
    *,
    session_id: str,
    continuation_count: int = 0,
    runtime_paths: RuntimePaths,
    config: Config,
    scope_context: ScopeSessionContext | None,
    turn_recorder: TurnRecorder,
    on_model_resolved: Callable[[str], None] | None = None,
    model_call_budget: ModelCallBudget | None = None,
    loop_control: TurnLoopControl | None = None,
    retry_messages: tuple[Message, ...] = (),
    inline_tool_approval: InlineToolApproval | None = None,
) -> _AgentRunContext:
    """Prepare one attempt of an agent response, as its ``continuation`` state asks, through metadata assembly."""
    model_name = continuation.active_model_name or ctx.active_model_name
    owner = continuation.owner_run if ctx.delegation_depth == 0 else None
    owner_effects = resolve_owner_run(owner)
    reusable = ctx.reusable_build
    can_continue = model_call_budget is None or (
        model_call_budget.limit is None or model_call_budget.started + 1 < model_call_budget.limit
    )
    proposal = (
        ctx.goal_start_invocation
        if ctx.delegation_depth == 0 and owner is None and continuation_count < TURN_CONTINUATION_LIMIT and can_continue
        else None
    )
    if reusable is not None and (proposal is not None) != is_goal_start(
        reusable.spec.model_functions.get("start_goal"),
    ):
        reusable = None
    ctx = replace(
        ctx,
        prompt=continuation.active_prompt,
        runtime_context_messages=(*ctx.runtime_context_messages, *retry_messages),
        live_vision=ctx.live_vision
        if not continuation_count and not ctx.delegation_depth and model_name == ctx.active_model_name
        else None,
        prompt_meta=EMPTY_META if turn_recorder.prompt_folded else ctx.prompt_meta,
        model_prompt=continuation.active_model_prompt,
        current_timestamp_ms=continuation.active_current_timestamp_ms,
        current_prompt_is_structured=continuation.active_current_prompt_is_structured,
        active_model_name=model_name,
        reusable_build=reusable
        if not owner_effects.owner_tool_offers and model_name == ctx.active_model_name
        else None,
        owner_run=owner,
        goal_start_invocation=proposal,
    )
    pipeline_timing = ctx.pipeline_timing
    if pipeline_timing is not None:
        pipeline_timing.mark("ai_prepare_start", overwrite=True)
    # Only a top-level standard reply can collect jobs, so only it hears which ended.
    if (
        ctx.delegation_depth == 0
        and ctx.agent_mode != "minimal"
        and (job_messages := await turn_start_job_context_messages())
    ):
        ctx = replace(ctx, runtime_context_messages=(*ctx.runtime_context_messages, *job_messages))
    prompt = await _prepare_agent_and_prompt(
        ctx,
        runtime_paths=runtime_paths,
        config=config,
        scope_context=scope_context,
        current_event_id=continuation.active_current_event_id,
        on_model_resolved=on_model_resolved,
        owner_effects=owner_effects,
        inline_tool_approval=inline_tool_approval,
    )
    build, execution = prompt.build, prompt.execution
    prepared_history = execution.prepared_history
    if pipeline_timing is not None:
        pipeline_timing.mark("history_ready", overwrite=True)
        note_prepared_history_timing(pipeline_timing, prepared_history)

    run_extra_content = build_prepared_history_metadata_content(prepared_history)
    metadata = build_matrix_run_metadata(
        ctx.reply_to_event_id,
        execution.unseen_event_ids,
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
        requester_id=ctx.requester_id,
        correlation_id=ctx.correlation_id,
        extra_metadata=deep_merge_metadata(without_run_usage(ctx.matrix_run_metadata), run_extra_content),
        owner_run=ctx.owner_run,
    )
    if build.surface.mode == "minimal":
        metadata = dict(metadata or {}) | {"agent_mode": "minimal"}
    if ctx.workflow_run_id is not None and (observation := running_child_run()) is not None:
        child = observation.child
        metadata.pop(FORK_POLICY, None)
        if child.workflow_fork_policy is None:
            allowed = config.get_agent(child.caller_agent_name).allowed_subagent_models
            requested = continuation.requested_model_name
            # An ordinary immediate switch may use a live grant this attempt's snapshot did not authorize.
            if allowed is None or requested is None or split_model_reference(requested)[0] in allowed:
                metadata[FORK_POLICY] = executed_fork_policy(child, config)
    metadata.pop(GOAL_START_INVOCATION_METADATA_KEY, None)
    if proposal and is_goal_start(build.spec.model_functions.get("start_goal")):
        metadata[GOAL_START_INVOCATION_METADATA_KEY] = ctx.goal_start_invocation

    return _AgentRunContext(
        turn=ctx,
        session_id=session_id,
        prepared_run=_PreparedAgentRun(
            build=build,
            spec=prompt.spec,
            runtime_model_name=execution.runtime_model_name,
            prepared_history=prepared_history,
            turn_input=TurnInput(
                context=execution.turn.context,
                prompt_runtime_event=wake_prompt_event(execution.turn.prompt.meta),
            ),
            prompt_id=execution.turn.prompt.id,
            prompt_text=execution.prompt_text,
            request_template=with_native_history(build.request_template, prepared_history.native_history),
            cli_context=prompt.cli_context,
            memory_copy=prompt.memory_copy,
            checkpoints=not ctx.inline_tools,
            start=_start_fresh_attempt,
            run_input=execution.run_input(),
        ),
        owner_effects=owner_effects,
        metadata=metadata,
        config=config,
        runtime_paths=runtime_paths,
        turn_recorder=turn_recorder,
        model_call_budget=model_call_budget,
        loop_control=loop_control,
    )


async def _prepare_paused_agent_run(
    ctx: ResponseTurnContext,
    run: TurnRunState,
    paused: PausedRun,
    state: _StreamingAttemptState,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    loop_control: TurnLoopControl | None,
) -> _AgentRunContext:
    """Rebuild the tools but keep the stored request and model."""
    record = paused.record
    scope = run.scope
    if scope.session is None:
        msg = "Paused run's session is no longer available"
        raise RuntimeError(msg)
    owner_effects = await resume_owner_run(record)
    model_name = paused.model.model_name
    _, build = await build_agent_off_loop(
        lambda: (
            paused.model,
            build_turn_agent(
                ctx,
                config,
                runtime_paths,
                runtime_model=paused.model,
                owner_effects=owner_effects,
                required_tool_names=paused.required_tool_names,
                require_persona_tool_routes=False,
            ),
        ),
        agent_name=ctx.entity_label,
    )
    metadata = record.metadata
    if (tool_context := get_tool_runtime_context()) is not None and tool_context.turn_restrictions.no_tools:
        metadata = dict(metadata or {})
        restamp_derived_turn_restrictions(metadata, tool_context.turn_restrictions)
        record = replace(record, metadata=metadata)
    turn_input = stored_turn_input(record.messages)
    history = PreparedHistoryState(
        replay_plan=configured_replay_plan(
            history_settings=build.history_settings,
            estimated_tokens=0,
            add_history_to_context=paused.replay_history,
        ),
        replays_persisted_history=paused.replay_history,
        native_history=None,
        prepared_context_tokens=prepared_context_tokens_from_metadata(metadata),
        pruned_tool_output_version=offered_tool_output_version(build.spec),
    )
    if (budget := ctx.scheduled_history_budget) is not None:
        history = prepared_history_with_scheduled_limit(history, budget.limit - len(turn_input.context))
    native = restore_native_history(
        build.spec.model,
        persisted_run=record,
        session=scope.session,
        replay_plan=history.replay_plan,
        history_settings=build.history_settings,
    )
    template = with_native_history(build.request_template, native)
    if build.spec.model.capabilities.system_updates:
        template = replace(
            template,
            prompt_hold=prompt_hold_path(scope.storage.path, scope.session_id),
            prompt_hold_pin=[],
        )

    _restore_paused_agent_output(state, paused, show_tool_calls=ctx.show_tool_calls)
    if turn_input.prompt_text is not None:
        run.record.user_message = turn_input.prompt_text
        run.record.user_message_is_structured = True

    async def start(
        continuation: _TurnRunContinuation,
        _attempt: _AgentAttempt,
        _run: RunContext,
    ) -> tuple[AsyncIterator[RunEvent], Sequence[ApprovalCall] | None]:
        if paused.before_resume is not None:
            await paused.before_resume(build)
        validate_approval_tool_owners(
            tool_owners_by_agent(build),
            own_approved_calls(record, paused.calls),
            pending_approval_requirements(record),
            runtime_paths,
        )
        return resume_from_approval(record, paused.calls, continuation, runtime_paths)

    return _AgentRunContext(
        turn=replace(ctx, agent_mode=build.surface.mode),
        session_id=scope.session_id,
        prepared_run=_PreparedAgentRun(
            build=build,
            spec=build.spec,
            runtime_model_name=model_name,
            prepared_history=replace(history, native_history=native),
            turn_input=turn_input,
            prompt_id=None,
            prompt_text=turn_input.prompt_text or "",
            request_template=template,
            cli_context=minimal_context_documents(
                build,
                enrichment=[*ctx.system_enrichment_items, *ctx.transient_enrichment_items],
            )
            if build.surface.mode == "minimal"
            else {},
            memory_copy=None,
            checkpoints=paused.checkpoints or bool(owner_effects.continue_after_text),
            start=start,
            before_persist=paused.before_persist,
        ),
        owner_effects=owner_effects,
        metadata=metadata,
        config=config,
        runtime_paths=runtime_paths,
        turn_recorder=run.record,
        model_call_budget=run.model_call_budget,
        loop_control=loop_control,
    )


def _resumed_turn_metadata(record: RunRecord, *, goal_started: bool) -> dict[str, Any] | None:
    """Carry the settled run into later attempts, linking consent even if no usage was reported."""
    metadata = record.metadata
    if not goal_started:
        return metadata
    linked = dict(metadata or {})
    linked[CONTINUED_RUNS_METADATA_KEY] = [*linked.get(CONTINUED_RUNS_METADATA_KEY, ()), record.run_id]
    return linked


def _restore_paused_agent_output(state: _StreamingAttemptState, paused: PausedRun, *, show_tool_calls: bool) -> None:
    """Start with what the reply already showed and recover calls missing from its trace."""
    state.assistant_text = (
        strip_matching_visible_tool_markers(paused.answer.text, paused.answer.tool_trace)
        if show_tool_calls
        else paused.answer.text
    )
    state.separate_next_text = bool(state.assistant_text)
    tools = [replace(tool, result=tool.answer) if tool.result is None else tool for tool in paused.record.tools or ()]
    trace = with_stored_calls(paused.answer.tool_trace, tools)
    state.tool_tracker.restore_pending(trace)
    state.observed_tool_calls = len(trace)
    for tool in tools:
        if any(entry.tool_call_id == tool.tool_call_id for entry in trace):
            continue
        if tool.is_paused or tool.result is not None or tool.is_error is not None:
            _track_stream_tool_started(state, ToolStarted(tool.call))
            if not tool.is_paused:
                state.tool_tracker.complete(tool.call)


def _finish_paused_agent_run(state: _StreamingAttemptState, record: RunRecord) -> Iterator[TextDelta | ToolCompleted]:
    """Show stored results and final text the resumed loop did not stream."""
    latest = {tool.tool_call_id: tool for tool in record.tools or ()}
    answered = answered_delegation_calls(record)
    for pending in tuple(state.pending_tools):
        tool = latest.get(pending.tool_call_id or "")
        if tool is None or (tool.is_paused and (None, tool.tool_call_id) not in answered):
            continue
        answer = tool.answer
        if answer is not None or tool.is_error is not None:
            call = replace(tool.call, result=answer)
            state.tool_tracker.complete(call)
            yield ToolCompleted(call)
    if record.status is RunStatus.completed and not state.streamed_text and (text := record.new_handover_content):
        state.assistant_text = append_stream_text(state.assistant_text, text, separate=True)
        yield TextDelta(text, separate=True)


async def run_delegated_child_response(  # noqa: C901 - owns the delegated response envelope
    child: DelegationChild,
    *,
    prompt: str,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    supports_native_tool_approval: bool = True,
    approval_config: Config | None = None,
    paused: PausedRun | None = None,
    correlation_id: str | None = None,
    tool_function_filter: Callable[[ToolFunction], bool] | None = None,
) -> str:
    """Execute the normal response envelope for a prepared child owned by either adapter.

    A paused child uses the config that the delegation driver already authorized.
    A detached caller can supply ``correlation_id`` and ``tool_function_filter`` explicitly; neither grants authority.
    """
    identity = child_execution_identity(child)
    authorized_config = config
    caller = replace(identity, agent_name=child.caller_agent_name)
    if paused is None:
        authorized_config = reauthorize_child(
            child,
            prompt,
            config=config,
            runtime_paths=runtime_paths,
            execution_identity=caller,
        )
        validate_fork_policy(child, authorized_config)
        if isinstance(authorized_config, str):
            return authorized_config
    # A caller's pre-approval overlay replaces the live config for the child's run.
    active_config = approval_config if approval_config is not None else authorized_config
    if active_config is not authorized_config:
        validate_fork_policy(child, active_config)
    knowledge = (
        None
        if child.worker_sandbox is not None
        else await resolve_agent_knowledge_access_async(
            child.child_agent_name,
            active_config,
            runtime_paths,
            refresh_scheduler=refresh_scheduler,
            execution_identity=identity,
            only=child.persona.kept_knowledge if child.persona is not None else None,
        )
    )
    context = get_tool_runtime_context()
    # The child's tools check reloads against the config its agent was built from, without the caller's approval
    # overlay: the overlay's base, or the live config it was authorized under, never the caller turn's older snapshot.
    built_from = config if approval_config is not None else authorized_config
    child_context = child_tool_runtime_context(context, child, config=built_from) if context is not None else None
    if child_context is not None:
        correlation_id, tool_function_filter = child_context.correlation_id, child_context.tool_function_filter
    observation = running_child_run()
    turn = ResponseTurnContext(
        agent_mode=child.agent_mode,
        persona=child.persona,
        worker_sandbox=child.worker_sandbox,
        entity_label=child.child_agent_name,
        session_id=child.session_id,
        run_id=child.run_id,
        correlation_id=correlation_id or uuid4().hex,
        reply_to_event_id=None,
        room_id=identity.room_id,
        thread_id=identity.resolved_thread_id,
        requester_id=identity.requester_id,
        matrix_run_metadata=paused.record.metadata if paused is not None else None,
        active_model_name=child.model_name,
        transient_enrichment_items=(
            () if knowledge is None else tuple(append_knowledge_availability_enrichment((), knowledge.unavailable))
        ),
        prompt=prompt,
        show_tool_calls=False,
        execution_identity=identity,
        refresh_scheduler=refresh_scheduler,
        knowledge=None if knowledge is None else knowledge.knowledge,
        include_interactive_questions=False,
        tool_function_filter=tool_function_filter,
        delegation_depth=child.depth,
        workflow_run_id=child.workflow_run_id,
        # Workflow children can inherit a team grant, which does not authorize direct CLI calls.
        agent_cli_in_shell=child.workflow_run_id is None,
        supports_native_tool_approval=(
            supports_native_tool_approval and child.agent_mode == "standard" and identity.channel != "headless"
        ),
    )
    requested_model_name: str | None = None

    def on_requested_model(model: str) -> None:
        nonlocal requested_model_name
        requested_model_name = model

    async def on_attempt_start(run_id: str, model_name: str) -> None:
        nonlocal requested_model_name
        if paused is not None and run_id == paused.record.run_id:
            return
        await note_child_run_id(
            child,
            run_id,
            runtime_paths,
            model_name=model_name,
            requested_model_name=requested_model_name,
        )
        requested_model_name = None
        if paused is not None:
            # A model switch is a new attempt and must still be authorized on the live route.
            live = reauthorize_child(
                child,
                prompt,
                config=config,
                runtime_paths=runtime_paths,
                execution_identity=caller,
            )
            validate_fork_policy(child, live)
            if isinstance(live, str):
                raise RuntimeError(live)

    sinks = TurnSinks(
        # Delegation recovery records a child's interruption.
        persist_interrupted=False,
        on_attempt_start=on_attempt_start,
        on_requested_model=on_requested_model,
        # The child's settlement adds what its subagents cost to its own.
        subagent_cost=None if observation is None else observation.subagent_cost,
    )
    # A child owns its own response and shell windows, even when called through the parent's CLI dispatch.
    with (
        cli_dispatch_scope(active=False),
        tool_runtime_context(child_context) if child_context is not None else detached_tool_scope(identity),
    ):
        result = await ai_response(
            turn,
            runtime_paths,
            active_config,
            sinks=sinks,
            resume=TurnResume(
                paused=paused,
                model_calls=paused.record.model_calls_before_resume if paused is not None else 0,
                include_folded_tool_outputs=paused is None,
            ),
        )
    if (
        paused is not None
        and result.failed is not None
        and (observation is None or observation.current_record() is None)
    ):
        raise result.failed.reply.error
    if observation is not None:
        if result.completed is not None and result.completed.status is RunStatus.error:
            reason = (
                EMPTY_RESPONSE_NOTICE if result.completed.is_empty else (result.text.strip() or EMPTY_RESPONSE_NOTICE)
            )
            observation.fail_current(reason)
        elif result.failed is not None:
            observation.fail_current(redact_sensitive_text(failure_text(result.failed.reply.error)))
    record = None if observation is None else observation.current_record()
    if record is None:
        return result.text
    stopped = reload_stopped_child_result(child, record)
    return (child_terminal_answer(record) if stopped is None else None) or record.unfinished_handoff(stopped)


def _with_background_tool_jobs(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
) -> ResponseTurnContext:
    """Run the turn's managed calls as background jobs while the instance runs them, unless they run inline."""
    return replace(
        ctx,
        background_tool_jobs=not ctx.inline_tools and background_tool_jobs_enabled(config, runtime_paths),
    )


@dataclass(frozen=True)
class TurnResult:
    """How one blocking agent turn ended: its reply text, and the attempt that ended it.

    A completed turn holds the attempt that completed it, and a turn that failed with a reply text holds that failure;
    a turn with neither was skipped, or refused before it ran, as one that names a configured team is.
    """

    text: str
    completed: CompletedAttempt | None = None
    failed: HandledAttempt | None = None
    # What the subagent turns whose results the turn received cost.
    subagent_cost: SubagentCost = field(default_factory=SubagentCost)
    stop_reason: LoopStopReason | Literal["completed", "error"] = "completed"
    model_calls: int = 0

    @cached_property
    def run_metadata(self) -> dict[str, Any]:
        """Return the run metadata of the attempt that ended the turn, built when read.

        It names that attempt's model and status, and its usage covers every attempt of the turn. Building it prices
        the usage, so a caller that reads only the text, such as a delegated child's parent, never pays for it.
        """
        ending = self.completed or self.failed
        build = ending.build_run_metadata if ending is not None else None
        with receiving_subagent_cost(self.subagent_cost):
            return build() if build is not None else {}


def _default_agent_model_call_budget(config: Config, name: str) -> ModelCallBudget:
    limit = config.resolve_scope(name).max_model_calls_per_turn if name in config.agents else None
    return ModelCallBudget(limit)


async def ai_response(
    ctx: ResponseTurnContext,
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    sinks: TurnSinks | None = None,
    resume: TurnResume | None = None,
    on_update: Callable[[AIStreamChunk], Awaitable[None]] | None = None,
) -> TurnResult:
    """Generate one agent response and return how its turn ended, its text collected from the turn's stream.

    ``sinks`` says how the turn records itself; the result holds the attempt that ended the turn, so any run metadata
    collector, completion, or failure sink ``sinks`` names is replaced. ``resume`` is where the turn starts, as
    ``stream_agent_response`` takes it.
    """
    completed: list[CompletedAttempt] = []
    failed: list[HandledAttempt] = []
    sinks = sinks or TurnSinks()
    subagent_cost = SubagentCost() if sinks.subagent_cost is None else sinks.subagent_cost
    budget = sinks.model_call_budget or _default_agent_model_call_budget(config, ctx.entity_label)
    reporting = replace(
        sinks,
        model_call_budget=budget,
        run_metadata_collector=None,
        on_completed=completed.append,
        on_failed=failed.append,
        subagent_cost=subagent_cost,
    )
    body, _tool_trace = await collect_streamed_response_content(
        stream_agent_response(ctx, runtime_paths, config, sinks=reporting, resume=resume),
        on_update=on_update,
        # Hidden tool calls still separate the text around them, as a streamed reply shows it.
        presentation=CollectedStreamPresentation(
            show_tool_calls=ctx.show_tool_calls,
            track_hidden_tools=True,
            preview_limits=config.defaults.tool_trace_preview.to_limits(),
        ),
    )
    completion = completed[-1] if completed else None
    failure = failed[-1] if failed else None
    is_error = failure is not None or (completion is not None and completion.status is RunStatus.error)
    return TurnResult(
        text=body,
        completed=completion,
        failed=failure,
        subagent_cost=subagent_cost,
        stop_reason="error" if is_error else budget.stop_reason or "completed",
        model_calls=budget.started,
    )


@timed("model_request_to_completion")
async def _process_stream_events(  # noqa: C901, PLR0912
    events: AsyncIterator[RunEvent],
    *,
    state: _StreamingAttemptState,
    show_tool_calls: bool,
    show_reasoning: bool,
    agent_name: str,
    pipeline_timing: DispatchPipelineTiming | None = None,
) -> AsyncGenerator[AIStreamChunk]:
    """Consume one streaming attempt, yielding chunks and mutating *state*."""
    try:
        async for event in events:
            await observe_child_event(event)
            if isinstance(event, ReasoningReset):
                if show_reasoning:
                    yield event
                continue
            if isinstance(event, ReasoningDelta):
                if show_reasoning and event.text:
                    yield event
                continue
            if isinstance(event, ToolProgress):
                yield event
                continue
            if isinstance(event, TextDelta):
                if not event.text:
                    continue
                if not state.streamed_text:
                    state.streamed_text = True
                    if pipeline_timing is not None:
                        pipeline_timing.mark("model_first_token")
                state.separate_next_text |= event.separate
                state.assistant_text = append_stream_text(
                    state.assistant_text,
                    event.text,
                    separate=state.separate_next_text,
                )
                if event.text.strip("\r\n"):
                    state.separate_next_text = False
                yield event
                continue

            if isinstance(event, ToolStarted):
                emit_timing_event(
                    "Dispatch tool-call timing",
                    phase="tool_call_started",
                    agent_name=agent_name,
                    tool_name=event.call.tool_name,
                    tool_call_id=event.call.tool_call_id,
                    show_tool_calls=show_tool_calls,
                )
                _track_stream_tool_started(state, event)
                yield event
                continue

            if isinstance(event, ToolCompleted):
                emit_timing_event(
                    "Dispatch tool-call timing",
                    phase="tool_call_completed",
                    agent_name=agent_name,
                    tool_name=event.call.tool_name,
                    tool_call_id=event.call.tool_call_id,
                    show_tool_calls=show_tool_calls,
                )
                state.tool_tracker.complete(event.call, origin=event.origin)
                yield event
                continue

            if isinstance(event, RunFinished):
                state.finished = True
                state.terminal.keep(event.record)
                if event.record.status is RunStatus.completed and event.record.content is not None:
                    yield event
                continue

            logger.debug("Skipping stream event", event_type=type(event).__name__)
    except ResponsePausedForApproval:
        raise
    except Exception as e:
        logger.warning("Error during streaming AI response", exc_info=True)
        state.error = e


async def _stream_agent_attempt_chunks(
    *,
    run_context: _AgentRunContext,
    attempt: _AgentAttempt,
    storage: RunStorage,
    state: _StreamingAttemptState,
    sinks: TurnSinks,
    requested_model_name: str | None,
    include_folded_tool_outputs: bool,
    on_usage_updated: TurnProgressHook | None = None,
) -> AsyncGenerator[AIStreamChunk]:
    """Start and consume one streaming agent attempt."""
    show_tool_calls = run_context.turn.show_tool_calls
    pipeline_timing = run_context.turn.pipeline_timing
    try:
        if requested_model_name is not None and sinks.on_requested_model is not None:
            sinks.on_requested_model(requested_model_name)
        if sinks.on_attempt_start is not None:
            await sinks.on_attempt_start(attempt.run_id, run_context.prepared_run.runtime_model_name)
        request_context = _attempt_request_log_context(run_context)
        with bind_llm_request_log_context(**request_context):
            if pipeline_timing is not None:
                pipeline_timing.mark_model_request()
            run_events = _start_agent_run(
                run_context,
                attempt,
                storage=storage,
                terminal=state.terminal,
                include_folded_tool_outputs=include_folded_tool_outputs,
                on_usage_updated=on_usage_updated,
                on_login_fallback=state.login_fallback.note,
            )
        events = stream_with_llm_request_log_context(run_events, request_context=request_context)
        chunks = _process_stream_events(
            events,
            state=state,
            show_tool_calls=show_tool_calls,
            show_reasoning=run_context.turn.show_reasoning,
            agent_name=run_context.agent_name,
            pipeline_timing=pipeline_timing,
        )
        async with closing_async_stream(run_events), closing_async_stream(events), aclosing(chunks):
            async for stream_chunk in chunks:
                yield stream_chunk
    except ResponsePausedForApproval:
        raise
    except Exception as e:
        logger.warning("Error starting streaming AI response", exc_info=True)
        state.error = e


def stream_agent_response(
    ctx: ResponseTurnContext,
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    sinks: TurnSinks | None = None,
    resume: TurnResume | None = None,
) -> AsyncIterator[AIStreamChunk]:
    """Generate one streaming agent response on the agent loop, yielding chunks and events as they become available.

    ``ctx`` carries every input of the turn (``entity_label`` names the agent, ``session_id`` is required, and
    ``requester_id`` is the Matrix sender used for prompt attribution); ``sinks`` receives what the turn writes back,
    and ``resume`` supplies a paused first attempt or the state carried from earlier attempts.
    """
    return context_bound_async_stream(
        context_factory=lambda: _agent_response_scope(ctx, config),
        stream_factory=lambda: _stream_agent_response(ctx, runtime_paths, config, sinks=sinks, resume=resume),
    )


async def _stream_agent_response(  # noqa: C901, PLR0915
    ctx: ResponseTurnContext,
    runtime_paths: RuntimePaths,
    config: Config,
    *,
    sinks: TurnSinks | None,
    resume: TurnResume | None,
) -> AsyncIterator[AIStreamChunk]:
    ctx = _with_background_tool_jobs(ctx, config, runtime_paths)
    sinks = sinks or TurnSinks()
    agent_name = ctx.entity_label
    if sinks.model_call_budget is None:
        sinks = replace(sinks, model_call_budget=_default_agent_model_call_budget(config, agent_name))

    def reply_error(
        error: Exception,
        *,
        model_name: str | None = None,
        record: AnyRunRecord | None = None,
    ) -> tuple[str, dict[str, Any]]:
        active = sinks.active_model() if sinks.active_model is not None else None
        model_label, provider = _agent_model_labels(
            config,
            model_name,
            record,
            active_model=active,
            fallback_model_name=ctx.active_model_name,
        )
        info = log_reply_error(
            error,
            agent_name=agent_name,
            runtime_paths=runtime_paths,
            model_label=model_label,
            provider=provider,
        )
        return info.plain_text, info.to_wire()

    def empty_reply_error_info(
        *,
        model_name: str | None,
        record: AnyRunRecord,
    ) -> dict[str, Any]:
        active = sinks.active_model() if sinks.active_model is not None else None
        model_label, provider = _agent_model_labels(
            config,
            model_name,
            record,
            active_model=active,
            fallback_model_name=ctx.active_model_name,
        )
        return empty_response_error_info(
            summary=EMPTY_RESPONSE_NOTICE,
            model_label=model_label,
            provider=provider,
        )

    logger.info("AI request", agent=agent_name, room_id=ctx.room_id)
    session_id = _turn_session_id(ctx)
    show_tool_calls = ctx.show_tool_calls
    try:
        _assert_agent_target(agent_name, config)
    except ValueError as e:
        text, error_info = reply_error(e)
        publish_error_run_metadata(sinks, error_info=error_info)
        yield FailedReply(text, e)
        return

    async def _run_attempt(  # noqa: C901, PLR0912, PLR0915
        run: TurnRunState,
        continuation_state: TurnContinuationRunState,
    ) -> AsyncGenerator[AIStreamChunk | AttemptResolved]:
        """Stream one agent attempt, ending with its ``AttemptResolved`` sentinel."""
        nonlocal ctx
        paused = run.paused
        state = _StreamingAttemptState(
            snapshot_ready=paused is None,
            tool_tracker=StreamingToolTracker(preview_limits=config.defaults.tool_trace_preview.to_limits()),
        )
        try:
            if paused is not None:
                run_context = await _prepare_paused_agent_run(
                    ctx,
                    run,
                    paused,
                    state,
                    config=config,
                    runtime_paths=runtime_paths,
                    loop_control=sinks.loop_control,
                )
            else:
                run_context = await _prepare_agent_run_context(
                    ctx,
                    continuation_state,
                    session_id=session_id,
                    runtime_paths=runtime_paths,
                    config=config,
                    scope_context=run.scope_context,
                    turn_recorder=run.record,
                    on_model_resolved=sinks.on_model_resolved,
                    model_call_budget=run.model_call_budget,
                    continuation_count=run.continuation_count,
                    loop_control=sinks.loop_control,
                    retry_messages=run.take_retry_messages(),
                    inline_tool_approval=sinks.inline_tool_approval,
                )
        except Exception as e:
            if skipped := skip_unapproved_attempt(ctx.participation, reason="preparation_failed"):
                logger.exception("Error preparing agent", agent=agent_name)
                yield AttemptResolved(skipped)
                return
            logger.warning("Error preparing agent", agent=agent_name, exc_info=True)
            text, error_info = reply_error(e, model_name=continuation_state.active_model_name)
            yield AttemptResolved(HandledAttempt(FailedReply(text, e), error_info=error_info))
            return
        prepared_run = run_context.prepared_run
        storage, attempt = _begin_attempt(run, run_context, continuation_state, stream_state=state)
        on_usage_updated = _prepare_live_ai_run_hook(
            sinks.live_ai_run if ctx.delegation_depth == 0 else None,
            config=config,
            prepared=prepared_run,
            preflight=attempt.preflight_record() if paused is None else None,
        )
        attempt_stream = _stream_agent_attempt_chunks(
            run_context=run_context,
            attempt=attempt,
            storage=storage,
            state=state,
            sinks=sinks,
            requested_model_name=continuation_state.requested_model_name,
            include_folded_tool_outputs=resume is None or resume.include_folded_tool_outputs,
            on_usage_updated=on_usage_updated,
        )
        async with closing_async_stream(attempt_stream):
            async for stream_chunk in attempt_stream:
                state.snapshot_ready = True
                yield stream_chunk

        record = state.terminal.record
        tools = _attempt_tool_executions(record, paused)
        goal_started = False
        if paused is not None and record is not None:
            goal_started = _approved_goal_started(run_context, record)
            metadata = _resumed_turn_metadata(record, goal_started=goal_started)
            ctx = replace(ctx, matrix_run_metadata=metadata)
            run.run_metadata = metadata
            run.record.prompt_folded |= stored_turn_input(record.messages).prompt_folded
            for chunk in _finish_paused_agent_run(state, record):
                yield chunk
        if state.error is not None:
            if skipped := skip_unapproved_attempt(ctx.participation, reason="run_failed_before_decision"):
                logger.error(
                    "Streaming AI response failed before participation decision",
                    agent=agent_name,
                    exc_info=state.error,
                )
                yield AttemptResolved(skipped)
            else:
                failure_text, error_info = reply_error(
                    state.error,
                    model_name=prepared_run.runtime_model_name,
                    record=record,
                )
                # Below the text this attempt already streamed, the error starts a paragraph of its own.
                shown = state.assistant_text
                yield AttemptResolved(
                    HandledAttempt(
                        FailedReply(append_stream_text(shown, failure_text, separate=True)[len(shown) :], state.error),
                        build_run_metadata=_attempt_run_metadata_builder(
                            run_context,
                            record if record is not None else attempt.preflight_record(),
                            RunStatus.error,
                            error_info=error_info,
                        ),
                        error_info=error_info,
                    ),
                )
            return
        if record is None or not state.finished:
            raise without_terminal_record(RunRecord, attempt.run_id)

        if skipped := skip_unapproved_attempt(ctx.participation, reason="participation_declined"):
            yield AttemptResolved(skipped)
            return

        if record.status is RunStatus.paused:
            paused_attempt = paused_attempt_from_response(
                record,
                toolkit_owners=tool_owners_by_agent(prepared_run.build),
            )
            if paused_attempt is None:
                raise pause_without_approval_error(record, entity_label="agent")
            for tool_event in _materialize_paused_agent_tool_events(state, paused_attempt.tools):
                yield tool_event
            yield AttemptResolved(
                replace(
                    paused_attempt,
                    runtime_model_name=prepared_run.runtime_model_name,
                    tool_trace=(
                        paused_attempt.tool_trace
                        if show_tool_calls
                        else tuple(pending.trace_entry for pending in state.pending_tools)
                    ),
                ),
            )
            return

        control_calls = cli_control_calls(attempt.run_id)
        if stopped := reload_stop_text(control_calls):
            # The run stopped after the refused call, before the model could answer: the reply ends with why.
            shown = state.assistant_text
            state.assistant_text = append_stream_text(shown, stopped, separate=True)
            yield TextDelta(state.assistant_text[len(shown) :])
        is_empty = _is_empty_reply(state, record)
        budget = run.model_call_budget
        explicit_stop = budget is not None and budget.stops_response
        completed_without_output = (
            not explicit_stop
            and not reply_ended_for_follow_up()
            and _stream_completed_without_visible_output(state, record)
        )
        final_status = RunStatus.error if completed_without_output else RunStatus.completed
        empty_error_info = (
            empty_reply_error_info(model_name=prepared_run.runtime_model_name, record=record)
            if completed_without_output
            else None
        )
        final_text = record.content or ""
        yield AttemptResolved(
            CompletedAttempt(
                status=final_status,
                login_fallback=state.login_fallback.notice,
                replayable_text=state.assistant_text or final_text,
                has_visible_content=bool(state.assistant_text or final_text),
                is_empty=is_empty,
                run_id=record.run_id,
                attempt_run_id=attempt.run_id,
                record=record,
                tool_executions=tools,
                owner_run=restore_owner_run(record),
                goal_started=goal_started,
                # The reload's stop ends the turn, also when a model switch in the same batch asked for another attempt.
                control_calls=control_calls,
                completed_tools=tuple(state.completed_tools),
                build_run_metadata=_attempt_run_metadata_builder(
                    run_context,
                    record,
                    final_status,
                    error_info=empty_error_info,
                ),
            ),
        )

    adapter = _agent_turn_adapter(
        agent_name=agent_name,
        user_message=(
            ctx.prompt
            if ctx.preserve_raw_prompt
            else _compose_current_turn_prompt(raw_prompt=ctx.prompt, model_prompt=ctx.model_prompt)
        ),
        session_id=session_id,
        runtime_paths=runtime_paths,
        config=config,
        execution_identity=ctx.execution_identity,
        run_attempt=_run_attempt,
        error_text=lambda error: reply_error(error)[0],
    )
    response_stream = stream_response_turn(
        ctx,
        adapter,
        sinks,
        resume=resume,
        continuation=_initial_agent_continuation(ctx),
        runtime_paths=runtime_paths,
    )
    # Close the driver generator deterministically when this wrapper unwinds so
    # its cleanup does not wait for event-loop async-generator finalization.
    async with aclosing(response_stream) as closing_stream:
        async for chunk in closing_stream:
            yield chunk
