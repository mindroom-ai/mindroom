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
from mindroom.agent_cli.minimal_agent import minimal_attempt, minimal_turn, presented_build
from mindroom.agent_cli.session import reload_stop_text
from mindroom.agent_loop.build import prompt_for_turn, tool_owners_by_agent
from mindroom.agent_loop.model_loop import ModelCallBudget
from mindroom.agent_loop.run import run_agent
from mindroom.agent_loop.spec import RunContext
from mindroom.agent_run_context import append_knowledge_availability_enrichment
from mindroom.agents import agent_build_can_overlap_file_memory, create_agent
from mindroom.ai_policy import agent_ai_policy_scope
from mindroom.ai_run_metadata import (
    build_ai_run_metadata_content,
    build_prepared_history_metadata_content,
    model_payload,
)
from mindroom.ai_runtime import EMPTY_RESPONSE_NOTICE, reply_ended_for_follow_up
from mindroom.approval.resume import resume_from_session
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.config.resolution import memory_backend as agent_memory_backend
from mindroom.config.resolution import recalls_knowledge_graph
from mindroom.constants import CLAUDE_CODE_PARKED_TTL_SECONDS
from mindroom.delegation.cost import SubagentCost, receiving_subagent_cost
from mindroom.delegation.execution import delegation_call_job, drive_delegation_stream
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
from mindroom.error_handling import empty_response_error_info, log_reply_error, model_error_labels
from mindroom.execution_preparation import (
    prepare_agent_execution_context,
    render_prepared_messages_text,
    transient_turn_messages,
)
from mindroom.failure_text import failure_text
from mindroom.goal_mode import START_GOAL_TOOL_OFFER, is_goal_start
from mindroom.history.interrupted_replay import TurnInput, stored_turn_input
from mindroom.history.mid_turn_compaction import without_run_usage
from mindroom.history.native import with_native_history
from mindroom.history.replay import compaction_marker
from mindroom.history.request_messages import build_request, replayed_history
from mindroom.history.runtime import note_prepared_history_timing
from mindroom.history.session_context import ScopeSessionContext, load_scope_session
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.history.types import HistoryScope
from mindroom.hooks.enrichment import (
    render_enrichment_block,
    render_system_enrichment_block,
    render_transient_context,
)
from mindroom.knowledge.search import KNOWLEDGE_SEARCH_TOOL_NAME
from mindroom.knowledge.utils import resolve_agent_knowledge_access_async
from mindroom.llm.events import RunFinished, ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import Message, is_parent_steering_message, wake_prompt_event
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
)
from mindroom.memory.prompting import strip_user_turn_time_prefix
from mindroom.metadata_merge import deep_merge_metadata
from mindroom.owner_run_options import (
    NO_OWNER_EFFECTS,
    resolve_owner_run,
    restore_owner_run,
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
    pause_without_approval_error,
    paused_attempt_from_response,
    publish_error_run_metadata,
    replays_as_turn,
    skip_unapproved_attempt,
    stream_response_turn,
    stream_with_llm_request_log_context,
)
from mindroom.run_metadata_keys import GOAL_START_INVOCATION_METADATA_KEY
from mindroom.run_storage import (
    RunStorage,
    TerminalRecord,
    bind_turn_session,
    persist_into,
    without_terminal_record,
)
from mindroom.timing import DispatchPipelineTiming, emit_timing_event, timed, timed_block, timing_scope
from mindroom.tool_jobs.notices import turn_start_job_context_messages
from mindroom.tool_jobs.settings import background_tool_jobs_enabled
from mindroom.tool_system.agent_tool_calls import cli_dispatch_scope
from mindroom.tool_system.context_bound_streams import closing_async_stream, context_bound_async_stream
from mindroom.tool_system.context_scope import get_tool_runtime_context, turn_disallows_tools
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    FailedReply,
    StreamingToolTracker,
    append_stream_text,
)
from mindroom.tool_system.runtime_context import (
    current_plugins,
    detached_tool_scope,
    live_runtime_config,
    tool_runtime_context,
)
from mindroom.tool_system.tool_function import ToolGate
from mindroom.tool_system.tool_hooks import implicit_tool_read_allowed
from mindroom.turn_continuation import TURN_CONTINUATION_LIMIT
from mindroom.turn_model import ModelScope, TurnModel, resolve_turn_model
from mindroom.usage.turn import with_prior_usage
from mindroom.workspaces import runs_in_sandbox_runner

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
    from mindroom.history.request_messages import TurnMessages
    from mindroom.history.tool_output_lookup import ToolOutputReader
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.history.types import MidTurnCompactionRequest, PreparedHistoryState, ScopeSummary
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.events import RunEvent
    from mindroom.llm.provider import ModelProvider, ModelRequest, ModelSelected
    from mindroom.llm.runs import AnyRunRecord, ProviderCalls, ToolExecution
    from mindroom.llm.usage import Decoded
    from mindroom.media_inputs import MediaInputs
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
    "run_delegated_child_response",
    "stream_agent_response",
]
AIStreamChunk = (
    TextDelta | ReasoningDelta | ReasoningReset | ToolStarted | ToolProgress | ToolCompleted | RunFinished | FailedReply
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


@dataclass(frozen=True)
class _PreparedAgentRun:
    """Prepared agent invocation state after history planning.

    ``spec`` is the build's spec with this turn's system messages, stable then turn; ``history`` and ``summary``
    are the stored history the request replays under the resolved plan, and ``turn`` is the new input around the
    prompt.
    ``cli_context`` holds the context documents a minimal turn's Bash reads through `mindroom-agent`.
    ``memory_copy`` is the file of the MEMORY.md copy the system messages hold, None when they hold none.
    """

    build: AgentBuild
    spec: AgentSpec
    turn: TurnMessages
    history: tuple[Message, ...]
    summary: ScopeSummary | None
    unseen_event_ids: list[str]
    prepared_history: PreparedHistoryState
    # Configured model name resolved at preparation time. Run metadata must use
    # this snapshot instead of re-resolving, because the per-thread override
    # store can change mid-run (for example via the thread_model tool).
    runtime_model_name: str
    cli_context: Mapping[str, ContextDocument]
    memory_copy: Path | None
    media: MediaInputs

    @property
    def prompt_text(self) -> str:
        """Return the prompt-visible text derived from the turn's messages."""
        return render_prepared_messages_text(self.turn.in_request_order())

    def run_input(self) -> list[Message]:
        """Return one attempt's request body, media on the prompt: the summary, the replayed history, then the turn."""
        return build_request(summary=self.summary, history=self.history, turn=self.turn, media=self.media)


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
    first_token_logged: bool = False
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
        make_text_chunk=TextDelta,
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
    # The settings of every request of this run: the build's, with the turn's native history filled in.
    request_template: ModelRequest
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
        tool_executions=record.tools or (),
        control_calls=controls,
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


def _begin_attempt(
    run: TurnRunState,
    run_context: _AgentRunContext,
    continuation: TurnContinuationRunState,
    *,
    stream_state: _StreamingAttemptState,
) -> tuple[RunStorage, _AgentAttempt]:
    """Record one prepared attempt on the turn's run state, and return where it is stored and its request."""
    prepared_run = run_context.prepared_run
    run.run_metadata = run_context.metadata
    turn = prepared_run.turn
    run.turn_input = TurnInput(context=turn.context, prompt_runtime_event=wake_prompt_event(turn.prompt.meta))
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
    if run_context.loop_control is not None or (budget is not None and budget.limit is not None):
        storage = replace(
            storage,
            before_persist=partial(_before_persist_attempt, run, run_context, continuation, stream_state),
        )
    metadata = with_prior_usage(run_context.metadata, run.prior_usage)
    if (workflow_run_id := run_context.turn.workflow_run_id) is not None:
        metadata = {**(metadata or {}), "workflow_run_id": workflow_run_id}
    attempt = run.attempt = _AgentAttempt(
        run_input=prepared_run.run_input(),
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
    prepared_run: _PreparedAgentRun,
    attempt: _AgentAttempt,
) -> TurnProgressHook | None:
    """Seed pre-flight provisional metadata and return the loop hook that updates it as requests settle."""
    if live_ai_run is None:
        return None
    live_ai_run.set_prepared_context(
        config,
        prepared_run.runtime_model_name,
        prepared_run.prepared_history,
        attempt.preflight_record(),
    )

    def _note_usage(loop_state: LoopState) -> None:
        live_ai_run.update_from_run(
            config,
            model_name=prepared_run.runtime_model_name,
            record=loop_state.record,
            messages=loop_state.messages,
            prepared_history=prepared_run.prepared_history,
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
            prompt_id=prepared.turn.prompt.id,
            lifecycle=ctx.compaction_lifecycle,
            turn_recorder=run_context.turn_recorder,
            # A voice call's turn, and a contact's, finishes its calls inside the turn and is never replayed.
            checkpoints=not ctx.inline_tools,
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
    events = run_agent(
        spec,
        attempt.run_input,
        ctx=run,
        hooks=hooks,
        persist=persist_into(terminal, storage),
        request_template=run_context.request_template,
        metadata=run.metadata,
        prior_provider_calls=attempt.prior_provider_calls,
    )
    driven = drive_delegation_stream(
        events,
        record_type=RunRecord,
        continue_parent=_TurnRunContinuation(
            run_context,
            spec=spec,
            hooks=hooks,
            storage=storage,
            terminal=terminal,
            compaction_requests=run.compaction_requests,
            tool_output_reader=run.tool_output_reader,
        ),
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
            request_template=self.run_context.request_template,
            compaction_requests=self.compaction_requests,
            tool_output_reader=self.tool_output_reader,
        )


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
        or ctx.worker_sandbox is not None
        or ctx.persona is not None
        or ctx.agent_mode == "minimal"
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


def _graph_recall_turn(ctx: ResponseTurnContext, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Only unrestricted, standard primary agent turns can read automatically."""
    return (
        recalls_knowledge_graph(config, ctx.entity_label)
        and ctx.agent_mode == "standard"
        and ctx.persona is None
        and ctx.worker_sandbox is None
        and ctx.tool_names is None
        and ctx.tool_function_filter is None
        and ctx.usage_kind is None
        and not runs_in_sandbox_runner(runtime_paths)
    )


def _allows_graph_recall(build: AgentBuild, config: Config, runtime_paths: RuntimePaths) -> bool:
    """An implicit read must not bypass a restricted, replaced or approval-gated graph search."""
    reader = build.spec.model_functions.get("knowledge_graph")
    if (
        reader is None
        or reader.registered_toolkit != "knowledge_graph"
        or reader.require_explicit_approval
        or reader.gate is ToolGate.CONFIRM
    ):
        return False
    live = live_runtime_config()
    for policy in (config,) if live is None or live is config else (config, live):
        if (
            not recalls_knowledge_graph(policy, build.spec.id)
            or tool_may_require_approval(
                policy,
                reader.name,
                agent_name=build.spec.id,
                fixed_arguments={"action": "search"},
            )
            or tool_may_require_approval(policy, KNOWLEDGE_SEARCH_TOOL_NAME, agent_name=build.spec.id)
        ):
            return False
    return implicit_tool_read_allowed(
        reader,
        config,
        runtime_paths,
        detached_registry=build.tool_hook_registry,
        live=live,
        provider_facing=True,
    )


async def _prepare_turn_memory(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    conversation: ConversationRef | None,
    *,
    recall_graph: bool = False,
) -> MemoryPromptParts:
    """Recall memories for a configured agent turn; personas and minimal turns recall none automatically."""
    if ctx.worker_sandbox is not None or ctx.persona is not None or ctx.agent_mode == "minimal":
        return MemoryPromptParts()
    return await build_memory_prompt_parts(
        ctx.prompt,
        ctx.entity_label,
        config,
        runtime_paths,
        execution_identity=ctx.execution_identity,
        conversation=conversation,
        **({"recall_graph": True} if recall_graph else {}),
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


async def _prompt_branch_overlap(
    ctx: ResponseTurnContext,
    config: Config,
    runtime_paths: RuntimePaths,
    backend: str,
    *,
    reuse_build: bool,
    graph_recall: bool,
) -> tuple[bool, str | None]:
    """Only overlap memory and agent build when neither needs the build's work or policy."""
    if graph_recall:
        return False, "graph_recall_tool_policy"
    if backend != "file":
        return backend == "mem0", None
    if reuse_build or await asyncio.to_thread(
        agent_build_can_overlap_file_memory,
        ctx.entity_label,
        config,
        runtime_paths.storage_root,
    ):
        return True, None
    return False, "default_workspace_scaffold_pending"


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
) -> _PreparedAgentRun:
    """Prepare the agent build, this turn's system messages (stable, then turn), and its request input.

    Returns the prepared run input plus history bookkeeping for one agent turn. ``on_model_resolved`` hears the
    turn's model as soon as it is resolved, before anything is built for it.
    """
    agent_name = ctx.entity_label
    execution_identity = ctx.execution_identity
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
            build = create_agent(
                agent_name,
                config,
                runtime_paths,
                model=runtime_model,
                provider=provider,
                knowledge=ctx.knowledge,
                plugins=current_plugins(config, runtime_paths),
                include_interactive_questions=ctx.include_interactive_questions,
                tool_function_filter=ctx.tool_function_filter,
                execution_identity=execution_identity,
                delegation_depth=ctx.delegation_depth,
                refresh_scheduler=ctx.refresh_scheduler,
                supports_native_tool_approval=ctx.supports_native_tool_approval,
                inline_tool_approval=inline_tool_approval,
                eager_deferred_tools=ctx.eager_deferred_tools,
                agent_mode=ctx.agent_mode,
                agent_cli_in_shell=ctx.agent_cli_in_shell,
                inline_tools=ctx.inline_tools,
                persona=ctx.persona,
                tool_names=ctx.tool_names,
                worker_sandbox=ctx.worker_sandbox,
                owns_run_tools=owns_scoped_replay,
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
        return runtime_model, _with_prompt_hold(ctx, build, scope_context)

    memory_backend = agent_memory_backend(config, agent_name)
    memory_conversation = _memory_conversation(ctx, config, runtime_paths, scope_context, provider=provider)
    graph_recall = _graph_recall_turn(ctx, config, runtime_paths)
    parallel_branches, serial_reason = await _prompt_branch_overlap(
        ctx,
        config,
        runtime_paths,
        memory_backend,
        reuse_build=reusable_build is not None,
        graph_recall=graph_recall,
    )
    if pipeline_timing is not None:
        pipeline_timing.note(
            prompt_branches_parallel=parallel_branches,
            prompt_branches_memory_backend=memory_backend,
            prompt_branches_serial_reason=serial_reason,
        )
    current_turn_prompt = _compose_current_turn_prompt(raw_prompt=ctx.prompt, model_prompt=ctx.model_prompt)
    if graph_recall:
        runtime_model, build = await build_agent_off_loop(_build_agent, agent_name=agent_name)
        prompt_parts = await _prepare_turn_memory(
            ctx,
            config,
            runtime_paths,
            memory_conversation,
            recall_graph=_allows_graph_recall(build, config, runtime_paths),
        )
    elif parallel_branches:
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
    recall = render_transient_context((prompt_parts.ephemeral_recall,))
    prepared_execution = await prepare_agent_execution_context(
        ctx,
        scope_context=scope_context,
        # Budget the wire tools, but choose the mark from the full surface, including the hidden CLI catalog.
        build=presented_build(build) if build.surface.mode == "minimal" else build,
        system_messages=system_messages,
        prompt=current_turn_prompt,
        transient_context_messages=(
            *owner_effects.context_messages(),
            *((Message(role="user", content=recall, is_turn_context=True, ephemeral=True),) if recall else ()),
            *transient_turn_messages(ctx, transient_turn_context),
        ),
        thread_history=ctx.thread_history,
        runtime_paths=runtime_paths,
        config=config,
        resolved_runtime_model=runtime_model,
        compaction_lifecycle=ctx.compaction_lifecycle,
        current_sender_id=ctx.current_sender_id or ctx.requester_id,
        current_timestamp_ms=ctx.current_timestamp_ms,
        current_event_id=current_event_id,
        current_prompt_is_structured=ctx.current_prompt_is_structured,
        pipeline_timing=pipeline_timing,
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
    history, summary = (
        replayed_history(
            scope_context.session,
            scope_context.scope,
            build.history_settings,
            prepared_execution.replay_plan,
        )
        if scope_context is not None
        else ([], None)
    )
    turn = prepared_execution.turn

    # Routine logs stay content-safe; detailed prompt text is emitted separately only at DEBUG.
    logger.info(
        "Preparing agent and prompt",
        agent=agent_name,
        message_count=len(turn.in_request_order()),
        history_message_count=len(history),
        unseen_event_count=len(prepared_execution.unseen_event_ids),
    )
    logger.debug(
        "Prepared agent full prompt",
        agent=agent_name,
        full_prompt=render_prepared_messages_text(turn.in_request_order()),
    )
    return _PreparedAgentRun(
        build=build,
        spec=replace(build.spec, system_messages=system_messages),
        turn=turn,
        history=tuple(history),
        summary=summary,
        unseen_event_ids=prepared_execution.unseen_event_ids,
        prepared_history=prepared_execution.prepared_history,
        runtime_model_name=runtime_model.model_name,
        cli_context=cli_context,
        memory_copy=memory_conversation.snapshot if memory_conversation is not None else None,
        media=prepared_execution.media,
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
    prepared_run = await _prepare_agent_and_prompt(
        ctx,
        runtime_paths=runtime_paths,
        config=config,
        scope_context=scope_context,
        current_event_id=continuation.active_current_event_id,
        on_model_resolved=on_model_resolved,
        owner_effects=owner_effects,
        inline_tool_approval=inline_tool_approval,
    )
    if pipeline_timing is not None:
        pipeline_timing.mark("history_ready", overwrite=True)
        note_prepared_history_timing(pipeline_timing, prepared_run.prepared_history)

    build = prepared_run.build
    request_template = with_native_history(build.request_template, prepared_run.prepared_history.native_history)
    run_extra_content = build_prepared_history_metadata_content(prepared_run.prepared_history)
    metadata = build_matrix_run_metadata(
        ctx.reply_to_event_id,
        prepared_run.unseen_event_ids,
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
        requester_id=ctx.requester_id,
        correlation_id=ctx.correlation_id,
        extra_metadata=deep_merge_metadata(without_run_usage(ctx.matrix_run_metadata), run_extra_content),
        owner_run=ctx.owner_run,
    )
    if build.surface.mode == "minimal":
        metadata = dict(metadata or {}) | {"agent_mode": "minimal"}
    metadata.pop(GOAL_START_INVOCATION_METADATA_KEY, None)
    if proposal and is_goal_start(build.spec.model_functions.get("start_goal")):
        metadata[GOAL_START_INVOCATION_METADATA_KEY] = ctx.goal_start_invocation

    return _AgentRunContext(
        turn=ctx,
        session_id=session_id,
        prepared_run=prepared_run,
        owner_effects=owner_effects,
        metadata=metadata,
        request_template=request_template,
        config=config,
        runtime_paths=runtime_paths,
        turn_recorder=turn_recorder,
        model_call_budget=model_call_budget,
        loop_control=loop_control,
    )


async def run_delegated_child_response(
    child: DelegationChild,
    *,
    prompt: str,
    config: Config,
    runtime_paths: RuntimePaths,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    supports_native_tool_approval: bool = True,
    approval_config: Config | None = None,
    predecessor: RunRecord | None = None,
    correlation_id: str | None = None,
    tool_function_filter: Callable[[ToolFunction], bool] | None = None,
) -> str:
    """Execute the normal response envelope for a prepared child owned by either adapter.

    The native delegation driver resumes a child that pauses for approval; the direct delegate tool, which cannot,
    passes ``supports_native_tool_approval=False``. A minimal child cannot pause for approval: approval-gated tools
    stay hidden from it, so no adapter ever has to resume it natively. ``predecessor`` is the resumed run whose model
    switch starts this envelope, and carries what the child's turn has used so far.
    A detached caller can supply ``correlation_id`` and ``tool_function_filter`` explicitly; neither grants authority.
    """
    identity = child_execution_identity(child)
    authorized_config = reauthorize_child(
        child,
        prompt,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=replace(identity, agent_name=child.caller_agent_name),
    )
    if isinstance(authorized_config, str):
        return authorized_config
    # A caller's pre-approval overlay replaces the live config for the child's run.
    active_config = approval_config if approval_config is not None else authorized_config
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
        matrix_run_metadata=None,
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
        await note_child_run_id(
            child,
            run_id,
            runtime_paths,
            model_name=model_name,
            requested_model_name=requested_model_name,
        )
        requested_model_name = None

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
                predecessor=predecessor,
                model_calls=predecessor.model_calls_before_resume if predecessor is not None else 0,
                include_folded_tool_outputs=predecessor is None,
            ),
        )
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
                if not state.first_token_logged:
                    state.first_token_logged = True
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
    and ``resume`` restores an attempt to settle, or counts the same-turn attempts spent and their usage, before the
    first fresh request.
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

    async def _run_attempt(  # noqa: C901
        run: TurnRunState,
        continuation_state: TurnContinuationRunState,
    ) -> AsyncGenerator[AIStreamChunk | AttemptResolved]:
        """Stream one agent attempt, ending with its ``AttemptResolved`` sentinel."""
        try:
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
        state = _StreamingAttemptState(
            tool_tracker=StreamingToolTracker(preview_limits=config.defaults.tool_trace_preview.to_limits()),
        )
        storage, attempt = _begin_attempt(run, run_context, continuation_state, stream_state=state)
        on_usage_updated = _prepare_live_ai_run_hook(
            sinks.live_ai_run if ctx.delegation_depth == 0 else None,
            config=config,
            prepared_run=prepared_run,
            attempt=attempt,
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
                yield stream_chunk

        record = state.terminal.record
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
                tool_executions=tuple(record.tools or ()),
                owner_run=restore_owner_run(record),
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
