"""Team turns: prepare a turn, run its leader, and render the reply through the turn driver.

``team_response_stream`` is the team envelope the response runner drives through the turn driver; it consumes one
``run_team`` event stream into a ``TeamStreamPresentation``, which a reply delivered whole collects. The reply shows
its trace through its chunks, keeps the configured member order, and adds each failed member run's reason when the
team run ends, as a resumed reply does. ``detached_team_events`` runs a roomless team turn under the same
leader hooks and storage, yielding raw events rather than a reply document.
"""

from __future__ import annotations

from contextlib import aclosing, contextmanager
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.agent_loop.model_loop import ModelCallBudget
from mindroom.agent_run_context import append_knowledge_availability_enrichment
from mindroom.ai_policy import team_ai_policy_scope, with_ai_policy_scope
from mindroom.ai_run_metadata import build_prepared_history_metadata_content, model_payload, with_prior_usage
from mindroom.ai_runtime import reply_ended_for_follow_up
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.budgets.pricing import model_prices, run_cost_usd
from mindroom.config.resolution import entity_timezone
from mindroom.error_handling import describe_reply_error, log_reply_error, model_error_labels
from mindroom.execution_preparation import (
    ThreadHistoryRenderLimits,
    prepare_bound_team_run_context,
    render_prepared_messages_text,
    transient_turn_messages,
)
from mindroom.helper_usage import helper_usage_context
from mindroom.history.interrupted_replay import TurnInput
from mindroom.history.mid_turn_compaction import without_run_usage
from mindroom.history.native import with_native_history
from mindroom.history.request_messages import build_request, replayed_history
from mindroom.history.runtime import note_prepared_history_timing
from mindroom.history.session_context import load_bound_scope_session
from mindroom.history.tool_output_lookup import bind_tool_output_reader
from mindroom.hooks.enrichment import (
    render_enrichment_block,
    render_system_enrichment_block,
    render_transient_context,
)
from mindroom.llm.message_meta import EMPTY_META
from mindroom.llm.messages import Message, wake_prompt_event
from mindroom.llm.provider import ModelRequest, RequestOverrides
from mindroom.llm.request_context import RequestAttribution, bind_llm_request_log_context
from mindroom.llm.runs import RunStatus, TeamRunRecord, run_tool_executions
from mindroom.logging_config import get_logger
from mindroom.loop_hooks import HookTurn, leader_loop_hooks, offered_tool_output_version
from mindroom.media_inputs import MediaInputs
from mindroom.metadata_merge import deep_merge_metadata
from mindroom.model_usage import context_input_tokens_from_counts
from mindroom.owner_run_options import resolve_owner_run, restore_owner_run
from mindroom.response_turn import (
    AttemptResolved,
    CompletedAttempt,
    HandledAttempt,
    PausedAttempt,
    ResponseTurnContext,
    TurnAdapter,
    TurnContinuationRunState,
    TurnSinks,
    build_llm_request_log_context,
    build_matrix_run_metadata,
    completed_attempt_followup,
    detached_turn_context,
    discard_empty_reply_messages,
    is_empty_reply,
    pause_without_approval_error,
    paused_attempt_from_response,
    publish_error_run_metadata,
    replays_as_turn,
    stream_response_turn,
    stream_with_llm_request_log_context,
)
from mindroom.run_storage import bind_turn_session, scope_run_storage
from mindroom.shell.background_scope import ShellBackgroundScope, bind_shell_background_scope
from mindroom.teams.attempt import TeamAttempt
from mindroom.teams.leader import LeaderRun, team_usage_progress_hook
from mindroom.teams.members import (
    ResolvedExactTeamMembers,
    build_team_spec,
    materialized_team_label,
    resolve_exact_team_members,
    resolve_team_members,
)
from mindroom.teams.presentation import (
    NO_TEAM_RESPONSE,
    TeamStreamPresentation,
    format_team_header,
)
from mindroom.teams.resume import TeamResume, continued_team_pause, drive_team_delegations, settle_quiet_team_answer
from mindroom.teams.runtime import leader_tool_specs, team_usage, team_usage_runs
from mindroom.teams.spec import TeamMode
from mindroom.tool_jobs.notices import turn_start_job_context_messages
from mindroom.tool_jobs.settings import background_tool_jobs_enabled
from mindroom.tool_system.context_bound_streams import closing_async_stream, context_bound_async_stream
from mindroom.tool_system.events import FailedReply, StructuredStreamChunk
from mindroom.tool_system.runtime_context import detached_tool_scope, live_config_context
from mindroom.tool_system.toolkit_run_state import InitialToolkitState
from mindroom.tool_system.worker_routing import execution_channel
from mindroom.turn_model import ModelScope, TurnModel, resolve_team_turn_models, resolve_turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping, Sequence

    from mindroom.agent_loop.build import InlineToolApproval
    from mindroom.agent_loop.model_loop import ContinueAfterTextHook
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.request_messages import TurnMessages
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.history.types import CompactionLifecycle, PreparedHistoryState, ScopeSummary
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.knowledge.utils import KnowledgeAvailabilityDetail
    from mindroom.llm.provider import ModelSelected
    from mindroom.llm.runs import AnyRunRecord
    from mindroom.llm.usage import RunMetrics
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.owner_run_options import OwnerRun
    from mindroom.reply_ai_run_progress import ReplyAiRunProgress
    from mindroom.response_turn import TurnRunState
    from mindroom.run_storage import RunStorage
    from mindroom.runtime_protocols import OrchestratorRuntime
    from mindroom.teams.members import BuiltTeam
    from mindroom.teams.runtime import TeamRunEvent, TeamUsageHook
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.tool_system.owner_tools import OwnerToolOffer
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_model import TeamTurnModelSelection, TurnBudget


logger = get_logger(__name__)

_MAX_LOG_MESSAGE_LENGTH = 500  # Maximum length for messages in team response logs
_MATRIX_TEAM_THREAD_HISTORY_RENDER_LIMITS = ThreadHistoryRenderLimits(
    max_messages=30,
    max_message_length=200,
    missing_sender_label="Unknown",
)
type TeamStreamChunk = str | StructuredStreamChunk | FailedReply


# ---------------------------------------------------------------------------
# Preparing a turn
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PreparedTeamExecution:
    """One team turn's prepared input: the turn around its prompt, the history it replays, and its run metadata."""

    turn: TurnMessages
    history: tuple[Message, ...]
    summary: ScopeSummary | None
    run_metadata: dict[str, Any] | None
    prepared_history: PreparedHistoryState
    # Configured model name resolved at preparation time. Run metadata must use
    # this snapshot instead of re-resolving, because the per-thread override
    # store can change mid-run (for example via the thread_model tool).
    runtime_model_name: str
    media: MediaInputs = field(default_factory=MediaInputs)

    @property
    def prompt_text(self) -> str:
        """Return the prompt-visible text derived from the turn's messages."""
        return render_prepared_messages_text(self.turn.in_request_order())

    def run_input(self) -> list[Message]:
        """Return one attempt's request body, media on the prompt: the summary, the replayed history, then the turn."""
        return build_request(summary=self.summary, history=self.history, turn=self.turn, media=self.media)


@with_ai_policy_scope(lambda *, config, built, **_: built.ai_policy_scope(config))
async def _prepare_materialized_team_execution(
    ctx: ResponseTurnContext,
    *,
    scope_context: ScopeSessionContext,
    built: BuiltTeam,
    message: str,
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    config: Config,
    runtime_paths: RuntimePaths,
    runtime_model: TurnModel,
    response_sender_id: str | None,
    current_sender_id: str | None,
    current_timestamp_ms: float | None = None,
    current_prompt_is_structured: bool = False,
    current_event_id: str | None = None,
    compaction_lifecycle: CompactionLifecycle | None = None,
    thread_history_render_limits: ThreadHistoryRenderLimits | None = None,
    pipeline_timing: DispatchPipelineTiming | None = None,
) -> _PreparedTeamExecution:
    """Prepare one built team's turn: its prompt and unseen context, the scope's history, and the run metadata."""
    spec = built.spec
    leader = spec.leader
    if job_messages := await turn_start_job_context_messages():
        ctx = replace(ctx, runtime_context_messages=(*ctx.runtime_context_messages, *job_messages))
    transient_turn_context = render_transient_context(
        (render_enrichment_block(list(ctx.transient_enrichment_items)),),
    )
    prepared_execution = await prepare_bound_team_run_context(
        ctx,
        scope_context=scope_context,
        leader_system_messages=leader.system_messages,
        leader_tools=leader_tool_specs(spec),
        model=leader.model,
        prompt=message,
        transient_context_messages=transient_turn_messages(ctx, transient_turn_context),
        thread_history=thread_history,
        runtime_paths=runtime_paths,
        config=config,
        timezone=built.timezone,
        history_settings=built.history_settings,
        active_model_name=runtime_model.model_name,
        active_context_window=runtime_model.context_window,
        response_sender_id=response_sender_id,
        current_sender_id=current_sender_id,
        current_timestamp_ms=current_timestamp_ms,
        current_event_id=current_event_id,
        current_prompt_is_structured=current_prompt_is_structured,
        compaction_lifecycle=compaction_lifecycle,
        thread_history_render_limits=thread_history_render_limits,
        pipeline_timing=pipeline_timing,
        pruned_tool_output_version=offered_tool_output_version(leader),
    )
    prepared_history = prepared_execution.prepared_history
    if pipeline_timing is not None:
        pipeline_timing.mark("history_ready")
        note_prepared_history_timing(pipeline_timing, prepared_history)
    # The stored team history this request replays under the resolved plan, and the scope summary.
    history, summary = replayed_history(
        scope_context.session,
        scope_context.scope,
        built.history_settings,
        prepared_history.replay_plan,
    )
    run_extra_content = build_prepared_history_metadata_content(prepared_history)
    run_metadata = build_matrix_run_metadata(
        ctx.reply_to_event_id,
        prepared_execution.unseen_event_ids,
        room_id=ctx.room_id,
        thread_id=ctx.thread_id,
        requester_id=ctx.requester_id,
        correlation_id=ctx.correlation_id,
        extra_metadata=deep_merge_metadata(without_run_usage(ctx.matrix_run_metadata), run_extra_content),
        owner_run=ctx.owner_run,
    )
    return _PreparedTeamExecution(
        turn=prepared_execution.turn,
        history=tuple(history),
        summary=summary,
        run_metadata=run_metadata,
        prepared_history=prepared_history,
        runtime_model_name=runtime_model.model_name,
        media=prepared_execution.media,
    )


# ---------------------------------------------------------------------------
# Running the leader and storing the turn
# ---------------------------------------------------------------------------


def _leader_run(
    built: BuiltTeam,
    prepared: _PreparedTeamExecution,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    storage: RunStorage,
    compaction_lifecycle: CompactionLifecycle | None,
    turn_recorder: TurnRecorder | None,
    wait_for_connectivity: bool,
    on_usage_updated: TeamUsageHook | None = None,
    on_login_fallback: Callable[[ModelSelected], None] | None = None,
    continue_after_text: tuple[ContinueAfterTextHook, ...] = (),
    model_call_budget: ModelCallBudget | None = None,
) -> LeaderRun:
    """Return how the leader of one prepared turn runs; a fold lands in the scope only when this request replays it."""
    history = prepared.prepared_history
    return LeaderRun(
        built=built,
        storage=storage,
        runtime_paths=runtime_paths,
        hooks=leader_loop_hooks(
            built,
            HookTurn(
                config=config,
                runtime_paths=runtime_paths,
                model_name=prepared.runtime_model_name,
                storage=storage,
                replay_plan=history.replay_plan,
                prompt_id=prepared.turn.prompt.id,
                lifecycle=compaction_lifecycle,
                turn_recorder=turn_recorder,
                history_inputs=history.resolved_inputs,
                allow_tool_output_pruning=history.allow_tool_output_pruning,
                pruned_tool_output_version=history.pruned_tool_output_version,
                continue_after_text=continue_after_text,
                on_login_fallback=on_login_fallback,
                model_call_budget=model_call_budget,
            ),
        ),
        request_template=with_native_history(
            ModelRequest(messages=(), overrides=RequestOverrides(wait_for_connectivity=wait_for_connectivity)),
            history.native_history,
        ),
        model_name=prepared.runtime_model_name,
        on_usage_updated=on_usage_updated,
        tool_output_reader=bind_tool_output_reader(storage, include_folded=True, replay_plan=history.replay_plan),
    )


# ---------------------------------------------------------------------------
# Roomless team turns
# ---------------------------------------------------------------------------


async def _build_detached_team(
    team_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    execution_identity: ToolExecutionIdentity,
    scope_context: ScopeSessionContext,
    unavailable_bases: dict[str, KnowledgeAvailabilityDetail],
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    *,
    models: TeamTurnModelSelection,
    correlation_id: str | None = None,
    inline_tool_approval: InlineToolApproval | None = None,
    owner_enrichment: str = "",
    owner_tool_offers: tuple[OwnerToolOffer, ...] = (),
) -> BuiltTeam:
    """Build one configured team, whose members build on their first delegation.

    Raises when the configured team's members are not supported.
    """
    team_config = config.teams[team_name]
    config.assert_team_agents_supported(team_config.agents, team_name=team_name)

    team_members = await resolve_exact_team_members(
        team_config.agents,
        config=config,
        runtime_paths=runtime_paths,
        execution_identity=execution_identity,
        unavailable_bases=unavailable_bases,
        refresh_scheduler=refresh_scheduler,
        active_model_names=models.member_model_names,
        correlation_id=correlation_id,
        inline_tool_approval=inline_tool_approval,
    )
    return await run_blocking_until_complete(
        partial(
            build_team_spec,
            members=team_members,
            mode=TeamMode(team_config.mode),
            config=config,
            runtime_paths=runtime_paths,
            scope_context=scope_context,
            execution_identity=execution_identity,
            model_name=models.team_model_name,
            configured_team_name=team_name,
            timezone=entity_timezone(config, team_name),
            owner_enrichment=owner_enrichment,
            owner_tool_offers=owner_tool_offers,
        ),
    )


async def detached_team_events(
    team_name: str,
    prompt: str,
    session_id: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    execution_identity: ToolExecutionIdentity,
    thread_history: Sequence[ResolvedVisibleMessage] | None = None,
    refresh_scheduler: KnowledgeRefreshScheduler | None = None,
    budget: TurnBudget | None = None,
    model_call_budget: ModelCallBudget | None = None,
    model_prompt: str | None = None,
    inline_tool_approval: InlineToolApproval | None = None,
    owner_run: OwnerRun | None = None,
) -> AsyncGenerator[TeamRunEvent]:
    """Prepare and stream one configured team's raw events outside Matrix; the caller serializes the session."""
    team_models = resolve_team_turn_models(
        config,
        runtime_paths,
        ModelScope(entity=team_name),
        config.teams[team_name].agents,
        budget,
    )
    owner_effects = resolve_owner_run(owner_run)
    unavailable_bases: dict[str, KnowledgeAvailabilityDetail] = {}
    with detached_tool_scope(execution_identity):
        # Like the Matrix turn driver, finish the off-loop load even if cancelled before releasing the session.
        scope_context = await run_blocking_until_complete(
            partial(
                load_bound_scope_session,
                member_names=[],
                session_id=session_id,
                runtime_paths=runtime_paths,
                config=config,
                execution_identity=execution_identity,
                team_name=team_name,
            ),
        )
        ctx = detached_turn_context(
            team_name,
            session_id=None,
            execution_identity=execution_identity,
            prompt=prompt,
            thread_history=thread_history,
        )
        # Drain member knowledge and spec preparation before releasing the detached session on cancellation.
        built = await run_coroutine_until_complete(
            _build_detached_team(
                team_name,
                config,
                runtime_paths,
                execution_identity,
                scope_context,
                unavailable_bases,
                refresh_scheduler,
                models=team_models,
                correlation_id=ctx.correlation_id,
                inline_tool_approval=inline_tool_approval,
                owner_enrichment=render_system_enrichment_block(owner_effects.enrichment),
                owner_tool_offers=owner_effects.owner_tool_offers,
            ),
        )
        logger.info(
            "Detached team turn",
            team=team_name,
            mode=built.spec.mode.value,
            members=len(built.spec.members),
            session_id=session_id,
        )
        ctx = replace(
            ctx,
            transient_enrichment_items=append_knowledge_availability_enrichment((), unavailable_bases),
            preserve_raw_prompt=model_prompt is not None,
            owner_run=owner_run,
        )
        prepared = await _prepare_materialized_team_execution(
            ctx,
            scope_context=scope_context,
            built=built,
            message=ctx.prompt if model_prompt is None else model_prompt,
            thread_history=ctx.thread_history,
            config=config,
            runtime_paths=runtime_paths,
            runtime_model=resolve_turn_model(
                config,
                runtime_paths,
                ModelScope(entity=team_name, explicit=team_models.team_model_name),
                None,
            ),
            response_sender_id=None,
            current_sender_id=None,
        )
    prompt_text = prepared.prompt_text
    request_context = build_llm_request_log_context(
        RequestAttribution(
            agent_id=f"team/{team_name}",
            session_id=session_id,
            room_id=None,
            thread_id=None,
            reply_to_event_id=None,
            requester_id=ctx.requester_id,
            correlation_id=ctx.correlation_id,
        ),
        prompt=prompt_text if model_prompt is None else prompt,
        model_prompt=model_prompt,
        full_prompt=prompt_text,
        metadata=prepared.run_metadata,
    )
    shell_scope = ShellBackgroundScope()

    @contextmanager
    def run_context() -> Iterator[None]:
        with (
            detached_tool_scope(execution_identity),
            helper_usage_context(scope_context),
            built.ai_policy_scope(config),
            bind_llm_request_log_context(**request_context),
            bind_shell_background_scope(shell_scope),
        ):
            yield

    def start() -> AsyncIterator[TeamRunEvent]:
        leader = _leader_run(
            built,
            prepared,
            config=config,
            runtime_paths=runtime_paths,
            storage=scope_run_storage(scope_context),
            compaction_lifecycle=None,
            turn_recorder=None,
            wait_for_connectivity=execution_channel(execution_identity) == "matrix",
            continue_after_text=owner_effects.continue_after_text,
            model_call_budget=model_call_budget,
        )
        return leader.start(
            prepared.run_input(),
            run_id=str(uuid4()),
            user_id=ctx.requester_id,
            metadata=prepared.run_metadata,
            records=None,
        )

    events = context_bound_async_stream(context_factory=run_context, stream_factory=start)
    try:
        async with closing_async_stream(events):
            async for event in events:
                yield event
    finally:
        with run_context():
            await run_coroutine_until_complete(shell_scope.close())


def detached_team_token_counts(record: TeamRunRecord) -> tuple[int, int]:
    """Return total input (including cached tokens) and output across the leader and member runs."""
    input_tokens = output_tokens = 0
    for run, metrics in team_usage_runs(record):
        tokens = metrics.tokens
        input_tokens += (
            context_input_tokens_from_counts(
                input_tokens=tokens.input_tokens,
                cache_read_tokens=tokens.cache_read_tokens,
                cache_write_tokens=tokens.cache_write_tokens,
                provider=run.model_provider,
                configured_provider=None,
                model_id=run.model,
            )
            or 0
        )
        output_tokens += tokens.output_tokens
    return input_tokens, output_tokens


def detached_team_cost_usd(record: TeamRunRecord | None, config: Config) -> float | None:
    """Return what a team completion's runs cost, priced as a team reply's run metadata prices them.

    The record a team run hands over holds all its usage, so only a run that handed none over has an unknown cost.
    """
    if record is None:
        return None
    cost = run_cost_usd(
        team_usage(record),
        model_provider=record.model_provider,
        model_id=record.model,
        prices=model_prices(config),
    )
    return 0.0 if cost is None else cost


# ---------------------------------------------------------------------------
# One team turn
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TeamTurnSpec:
    """Which team one turn runs: its members and mode, the runtime that builds them, and the models they run."""

    agent_names: Sequence[str]
    mode: TeamMode
    orchestrator: OrchestratorRuntime
    # The members' models chosen for the turn.
    member_model_names: Mapping[str, str]
    model_name: str | None = None
    configured_team_name: str | None = None
    # The Matrix account the team's reply is sent from, which its prompt names.
    response_sender_id: str | None = None


@dataclass
class _TeamTurn:
    """The constants of one team turn, shared by its attempts, and the members its latest attempt runs with.

    ``members`` are the ones the turn resolved, on the model the latest switch for the current response chose.
    ``config`` is the config the turn started with, which every attempt builds its leader and members under, as an
    agent turn runs on the config it was given; ``spec.orchestrator`` supplies the runtime paths and the knowledge
    refresh scheduler.
    """

    ctx: ResponseTurnContext
    spec: TeamTurnSpec
    config: Config
    members: ResolvedExactTeamMembers
    # The zone of the entity whose bot runs the turn, which dates all of it.
    timezone: str
    member_toolkit_states: dict[str, InitialToolkitState] = field(default_factory=dict)

    @property
    def runtime_paths(self) -> RuntimePaths:
        return self.spec.orchestrator.runtime_paths

    @property
    def configured_team_name(self) -> str | None:
        return self.spec.configured_team_name

    @property
    def execution_identity(self) -> ToolExecutionIdentity | None:
        return self.ctx.execution_identity

    @property
    def entity_name(self) -> str:
        """The name the team's run records and request logs carry: the configured team, or the materialized label."""
        return self.configured_team_name or self.ctx.entity_label

    @property
    def session_id(self) -> str:
        """The turn's session id; team turns always run with one."""
        assert self.ctx.session_id is not None
        return self.ctx.session_id

    def request_log_context(
        self,
        *,
        prompt: str,
        run_input: Sequence[Message],
        metadata: dict[str, object] | None,
    ) -> dict[str, object]:
        """Return the request-log context of one attempt's leader requests, which carry the team's name."""
        ctx = self.ctx
        return build_llm_request_log_context(
            RequestAttribution(
                agent_id=self.entity_name,
                session_id=self.session_id,
                room_id=ctx.room_id,
                thread_id=ctx.thread_id,
                reply_to_event_id=ctx.reply_to_event_id,
                requester_id=ctx.requester_id,
                correlation_id=ctx.correlation_id,
            ),
            prompt=prompt,
            model_prompt=None,
            full_prompt=render_prepared_messages_text(run_input),
            metadata=metadata,
        )

    def members_for_attempt(self, continuation_state: TurnContinuationRunState) -> ResolvedExactTeamMembers:
        """Return the attempt's members: the latest attempt's, on the model a switch moved the turn to.

        Each attempt's team builds only the members its leader delegates to.
        """
        if continuation_state.active_model_name is not None:
            self.members = replace(
                self.members,
                model_names=dict.fromkeys(self.members.requested_agent_names, continuation_state.active_model_name),
            )
        return self.members

    async def start_attempt(
        self,
        run: TurnRunState,
        continuation_state: TurnContinuationRunState,
        *,
        on_model_resolved: Callable[[str], None] | None = None,
        live_ai_run: ReplyAiRunProgress | None = None,
    ) -> tuple[TeamAttempt, AsyncIterator[TeamRunEvent]]:
        """Build the attempt's team and prepared input, and return its state with the run's event stream."""
        members = self.members_for_attempt(continuation_state)
        config = self.config
        execution_identity = self.execution_identity
        # Resolve the runtime model once here and hand it down so the team spec and the run metadata cannot disagree.
        runtime_model = resolve_turn_model(
            config,
            self.runtime_paths,
            ModelScope(
                entity=self.configured_team_name,
                room_id=self.ctx.room_id,
                thread_id=self.ctx.thread_id,
                explicit=continuation_state.active_model_name or self.spec.model_name,
            ),
            None,
        )
        # Heard before the team is built, so a failure from here on names this model.
        if on_model_resolved is not None:
            on_model_resolved(runtime_model.model_name)
        owner = continuation_state.owner_run
        owner_effects = resolve_owner_run(owner)
        built = build_team_spec(
            members=members,
            mode=self.spec.mode,
            config=config,
            runtime_paths=self.runtime_paths,
            scope_context=run.scope,
            execution_identity=execution_identity,
            model_name=runtime_model.model_name,
            configured_team_name=self.configured_team_name,
            timezone=self.timezone,
            system_enrichment=render_system_enrichment_block(self.ctx.system_enrichment_items),
            owner_enrichment=render_system_enrichment_block(owner_effects.enrichment),
            owner_tool_offers=owner_effects.owner_tool_offers,
        )
        for member in built.spec.members:
            if (saved := self.member_toolkit_states.get(member.id)) is not None:
                member.set_restored_state(saved)
        prepared = await _prepare_materialized_team_execution(
            replace(
                self.ctx,
                prompt_meta=EMPTY_META if run.record.prompt_folded else self.ctx.prompt_meta,
                owner_run=owner,
            ),
            scope_context=run.scope,
            built=built,
            message=continuation_state.active_prompt,
            thread_history=self.ctx.thread_history,
            config=config,
            runtime_paths=self.runtime_paths,
            runtime_model=runtime_model,
            response_sender_id=self.spec.response_sender_id,
            current_sender_id=self.ctx.current_sender_id or self.ctx.requester_id,
            current_timestamp_ms=continuation_state.active_current_timestamp_ms,
            current_event_id=continuation_state.active_current_event_id,
            current_prompt_is_structured=continuation_state.active_current_prompt_is_structured,
            compaction_lifecycle=self.ctx.compaction_lifecycle,
            thread_history_render_limits=_MATRIX_TEAM_THREAD_HISTORY_RENDER_LIMITS,
            pipeline_timing=self.ctx.pipeline_timing,
        )
        if live_ai_run is not None:
            live_ai_run.set_prepared_context(
                config,
                prepared.runtime_model_name,
                prepared.prepared_history,
                prior_usage=tuple(run.prior_usage.values()),
            )
        run.run_metadata = prepared.run_metadata
        turn = prepared.turn
        run.turn_input = TurnInput(context=turn.context, prompt_runtime_event=wake_prompt_event(turn.prompt.meta))
        presentation = TeamStreamPresentation.new(
            members.requested_agent_names,
            members.display_names,
            show_tool_calls=self.ctx.show_tool_calls,
            preview_limits=config.defaults.tool_trace_preview.to_limits(),
        )
        attempt = TeamAttempt(
            run_id=continuation_state.active_run_id or str(uuid4()),
            members=members,
            team=built.spec,
            presentation=presentation,
            team_name=self.entity_name,
            configured_team_name=self.configured_team_name,
            runtime_model_name=prepared.runtime_model_name,
            prepared_history=prepared.prepared_history,
        )
        run.attempt = attempt
        logger.info(
            "executing_team_response",
            agent_count=len(members.requested_agent_names),
            mode=self.spec.mode.value,
        )
        run_input = prepared.run_input()
        logger.info(
            "team_prompt_preview",
            agents=members.display_names,
            prompt_preview=prepared.prompt_text[:_MAX_LOG_MESSAGE_LENGTH],
        )
        storage = bind_turn_session(run, replays=partial(self.replays, budget=run.model_call_budget))
        if run.model_call_budget is not None and run.model_call_budget.limit is not None:
            storage = replace(storage, before_persist=partial(self._before_persist_attempt, run, continuation_state))
        on_usage_updated = (
            team_usage_progress_hook(
                live_ai_run,
                config=config,
                model_name=prepared.runtime_model_name,
                prepared_history=prepared.prepared_history,
            )
            if live_ai_run is not None
            else None
        )
        leader = _leader_run(
            built,
            prepared,
            config=config,
            runtime_paths=self.runtime_paths,
            storage=storage,
            compaction_lifecycle=self.ctx.compaction_lifecycle,
            turn_recorder=run.record,
            wait_for_connectivity=execution_channel(execution_identity) == "matrix",
            on_usage_updated=on_usage_updated,
            continue_after_text=owner_effects.continue_after_text,
            on_login_fallback=attempt.login_fallback.note,
            model_call_budget=run.model_call_budget,
        )
        request_context = self.request_log_context(
            prompt=continuation_state.active_prompt,
            run_input=run_input,
            metadata=prepared.run_metadata,
        )
        with bind_llm_request_log_context(**request_context):
            if self.ctx.pipeline_timing is not None:
                self.ctx.pipeline_timing.mark_model_request()
            events = leader.start(
                run_input,
                run_id=attempt.run_id,
                user_id=self.ctx.requester_id,
                # The team run's record keeps the usage of the attempts the turn spent before it.
                metadata=with_prior_usage(prepared.run_metadata, run.prior_usage),
                records=attempt.records,
            )
        events = drive_team_delegations(
            events,
            TeamResume(
                leader=leader,
                records=attempt.records,
                plan=prepared.prepared_history.replay_plan,
                user_id=self.ctx.requester_id,
            ),
            team_name=self.entity_name,
            config=config,
            runtime_paths=self.runtime_paths,
            execution_identity=execution_identity,
            refresh_scheduler=self.spec.orchestrator.knowledge_refresh_scheduler,
        )
        return attempt, stream_with_llm_request_log_context(events, request_context=request_context)

    async def run_attempt(
        self,
        run: TurnRunState,
        continuation_state: TurnContinuationRunState,
        *,
        on_model_resolved: Callable[[str], None] | None = None,
        live_ai_run: ReplyAiRunProgress | None = None,
    ) -> AsyncGenerator[TeamStreamChunk | AttemptResolved]:
        """Stream one team attempt as its document grows, ending with its ``AttemptResolved`` sentinel."""
        attempt, events = await self.start_attempt(
            run,
            continuation_state,
            on_model_resolved=on_model_resolved,
            live_ai_run=live_ai_run,
        )
        prior_usage = tuple(run.prior_usage.values())
        shown: str | None = None
        try:
            async with closing_async_stream(events):
                async for event in events:
                    if not attempt.apply(event):
                        continue
                    chunk = attempt.chunk(finished=False)
                    if chunk is not None:
                        shown = chunk.content
                        yield chunk
        except Exception as error:
            logger.exception("team_response_failed", agents=attempt.members.display_names)
            text, error_info = self.failure_reply(error, attempt=attempt)
            yield AttemptResolved(
                HandledAttempt(
                    FailedReply(text, error),
                    build_run_metadata=self.run_metadata_builder(
                        attempt,
                        RunStatus.error,
                        prior_usage,
                        error_info=error_info,
                    ),
                    error_info=error_info,
                ),
            )
            return
        finally:
            # A failed run's deltas never show why it failed. However the team run ended, finished, failed, or stopped,
            # it stored its record before its events ended, and the document adds each failed run's reason from it, so
            # the reply and what the turn records show the reason.
            if (stored := attempt.records.record) is not None:
                attempt.show_failure_reasons(stored)
            self._carry_member_toolkit_states(attempt)
        record = attempt.terminal_record()
        if record.status is RunStatus.paused:
            paused = self.resolve_paused(attempt, record)
            if paused.response_text or shown is not None:
                yield StructuredStreamChunk(
                    content=paused.response_text,
                    tool_trace=list(paused.tool_trace),
                    presentation_state=paused.response_presentation_state,
                )
            yield AttemptResolved(paused)
            return
        silent_answer = (
            settle_quiet_team_answer(attempt.presentation, record, record.ended_member_runs)
            if self.ctx.allow_no_report_response
            else None
        )
        if silent_answer is not None:
            # A quiet scheduled check that found nothing replies with the leader's bare answer, which delivery then
            # suppresses, instead of a team document around it.
            # The document's trace stays, as the streamed reply keeps it.
            shown = silent_answer
            yield StructuredStreamChunk(content=shown, tool_trace=None)
        # The finished reply adds what no live chunk showed: a failed member run's reason, or the no-consensus note
        # when only members spoke.
        elif (chunk := attempt.chunk(finished=True)) is not None and chunk.content != shown:
            shown = chunk.content
            yield chunk
        yield AttemptResolved(
            self.resolve_completed(
                attempt,
                record,
                prior_usage,
                shown=shown is not None,
                silent_answer=silent_answer,
                budget_stopped=run.model_call_budget is not None and run.model_call_budget.stops_response,
            ),
        )

    def _carry_member_toolkit_states(self, attempt: TeamAttempt) -> None:
        """Remember member toolkit state for the next attempt without building unused members."""
        for member in attempt.team.members:
            if (state := member.snapshot_reusable_state()) is not None:
                self.member_toolkit_states[member.id] = InitialToolkitState(state)
            elif member.built is not None and member.built.spec.toolkit_checkpoints:
                # A refused state must not become a fresh toolkit when the member is rebuilt.
                self.member_toolkit_states[member.id] = InitialToolkitState(None)

    def run_metadata_builder(
        self,
        attempt: TeamAttempt,
        status: RunStatus,
        prior_usage: tuple[RunMetrics, ...],
        *,
        error_info: Mapping[str, Any] | None = None,
    ) -> Callable[[], dict[str, Any]] | None:
        """Return how to build the attempt's run metadata, or None when the run stored no record.

        ``prior_usage`` is the usage of the turn's attempts before this one, which it publishes if it ends the turn.
        """
        if attempt.records.record is None:
            return None
        return partial(
            attempt.metadata_content,
            self.config,
            session_id=self.session_id,
            status=status,
            prior_usage=prior_usage,
            error_info=error_info,
            ended_for_follow_up=reply_ended_for_follow_up(),
        )

    def resolve_paused(self, attempt: TeamAttempt, record: TeamRunRecord) -> PausedAttempt:
        """Return the pause the lifecycle owner asks the requester about, in the document its events built.

        The pause freezes that document; the approval card says what it waits for.
        """
        paused = paused_attempt_from_response(record, toolkit_owners=attempt.team.tool_owners())
        if paused is None:
            raise pause_without_approval_error(record, entity_label="team")
        return replace(
            continued_team_pause(attempt.presentation, paused, quiet=self.ctx.allow_no_report_response),
            runtime_model_name=attempt.runtime_model_name,
            team_member_model_names=tuple(sorted(attempt.members.model_names.items())),
        )

    def resolve_completed(
        self,
        attempt: TeamAttempt,
        record: TeamRunRecord,
        prior_usage: tuple[RunMetrics, ...],
        *,
        shown: bool,
        silent_answer: str | None,
        budget_stopped: bool,
    ) -> CompletedAttempt:
        """Return the completed attempt: what its reply still has to show, what replays, and the turn's metadata.

        ``shown`` says whether the attempt's chunks showed a document; one that showed nothing ends with the
        no-response line unless it yielded for a follow-up. ``silent_answer`` is the bare answer of a quiet turn.
        """
        tool_executions = run_tool_executions(record)
        header = format_team_header(attempt.members.display_names)
        # The text records the document the attempt's events built and its failed runs' reasons, in the configured
        # member order, without tool markers: the chunks show the trace. The "No team response generated." fallback is
        # display chrome, not replayable assistant text.
        body_text = attempt.presentation.text_without_tool_markers(finished=True)
        has_visible_output = bool(body_text)
        is_empty = is_empty_reply(record)
        rendered = header + (body_text or NO_TEAM_RESPONSE)
        if not (shown or has_visible_output) and (budget_stopped or reply_ended_for_follow_up()):
            rendered = ""
        replayable_text = rendered if has_visible_output else ""
        if silent_answer is not None:
            replayable_text = silent_answer
        logger.info(
            "team_response_preview",
            agents=attempt.members.display_names,
            response_preview=rendered[:_MAX_LOG_MESSAGE_LENGTH],
        )
        if len(rendered) > _MAX_LOG_MESSAGE_LENGTH:
            logger.debug("team_response_full", agents=attempt.members.display_names, response=rendered)
        return CompletedAttempt(
            response_text="" if shown else rendered,
            replayable_text=replayable_text,
            has_visible_content=has_visible_output,
            is_empty=is_empty,
            run_id=record.run_id,
            attempt_run_id=attempt.run_id,
            usage=team_usage(record),
            tool_executions=tuple(tool_executions),
            owner_run=restore_owner_run(record),
            completed_tools=tuple(attempt.presentation.tool_tracker.completed_tools),
            build_run_metadata=self.run_metadata_builder(attempt, record.status, prior_usage),
            login_fallback=attempt.login_fallback.notice,
        )

    def _before_persist_attempt(
        self,
        run: TurnRunState,
        continuation: TurnContinuationRunState,
        record: AnyRunRecord,
    ) -> None:
        """Decide budget stops before the leader's record is stored."""
        if not isinstance(record, TeamRunRecord) or record.status is not RunStatus.completed:
            return
        empty = is_empty_reply(record)
        completed_attempt_followup(
            self.ctx,
            run,
            continuation,
            is_empty=empty,
            tool_executions=run_tool_executions(record),
        )
        if empty and run.model_call_budget is not None and run.model_call_budget.stops_response:
            discard_empty_reply_messages(record)

    def replays(self, record: AnyRunRecord, *, budget: ModelCallBudget | None) -> bool:
        """Keep a stopped leader's prompt even when its attempt had no output."""
        stopped = isinstance(record, TeamRunRecord) and budget is not None and budget.stops_response
        return replays_as_turn(self.ctx, record, is_empty=is_empty_reply(record) and not stopped)

    def failure_reply(
        self,
        error: Exception,
        *,
        attempt: TeamAttempt | None = None,
        active_model: Mapping[str, str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if attempt is not None:
            record = attempt.records.record
            resolved_name = (
                record.model_name if record is not None and record.model_name else None
            ) or attempt.runtime_model_name
            model: Mapping[str, str] | None = model_payload(
                self.config,
                resolved_name,
                model_id=record.model if record is not None else None,
                provider=record.model_provider if record is not None else None,
            )
        else:
            model = active_model
        model_label, provider = model_error_labels(model)
        info = log_reply_error(
            error,
            agent_name=self.ctx.entity_label,
            runtime_paths=self.runtime_paths,
            model_label=model_label,
            provider=provider,
        )
        text = f"[{self.ctx.entity_label}] {info.plain_text}" if self.ctx.entity_label else info.plain_text
        return text, info.to_wire(fallback=text)

    def load_scope(self) -> ScopeSessionContext:
        return load_bound_scope_session(
            member_names=self.members.requested_agent_names,
            session_id=self.session_id,
            runtime_paths=self.runtime_paths,
            config=self.config,
            execution_identity=self.execution_identity,
            team_name=self.configured_team_name,
        )

    def initial_continuation(self) -> TurnContinuationRunState:
        """Return the turn's first continuation state, which answers the team's message."""
        return TurnContinuationRunState.initial(
            prompt=self.ctx.prompt,
            model_prompt=None,
            current_timestamp_ms=self.ctx.current_timestamp_ms,
            current_prompt_is_structured=self.ctx.current_prompt_is_structured,
            current_event_id=self.ctx.reply_to_event_id,
            run_id=self.ctx.run_id,
            continuation_model_prompt_tail="",
            owner_run=self.ctx.owner_run,
        )


async def _team_turn(spec: TeamTurnSpec, ctx: ResponseTurnContext, config: Config) -> _TeamTurn | FailedReply:
    """Resolve the team's members and return the turn's constants, or the reply that explains why it cannot run."""
    orchestrator = spec.orchestrator
    if not ctx.session_id:
        msg = "team response turns require ResponseTurnContext.session_id"
        raise ValueError(msg)
    unavailable_bases: dict[str, KnowledgeAvailabilityDetail] = {}
    try:
        team_members = await resolve_team_members(
            spec.agent_names,
            orchestrator,
            ctx.execution_identity,
            config=config,
            unavailable_bases=unavailable_bases,
            reason_prefix="Team request",
            configured_team_name=spec.configured_team_name,
            active_model_names=spec.member_model_names,
        )
    except ValueError as exc:
        return FailedReply(str(exc), exc)
    return _TeamTurn(
        ctx=replace(
            ctx,
            entity_label=materialized_team_label(team_members.display_names),
            background_tool_jobs=background_tool_jobs_enabled(config, orchestrator.runtime_paths),
            transient_enrichment_items=append_knowledge_availability_enrichment(
                ctx.transient_enrichment_items,
                unavailable_bases,
            ),
        ),
        spec=spec,
        config=config,
        members=team_members,
        # ``ctx`` still names the entity whose bot runs the turn; the turn's own context took the team's label above.
        timezone=entity_timezone(config, ctx.entity_label),
    )


# ---------------------------------------------------------------------------
# The envelope
# ---------------------------------------------------------------------------


def team_response_stream(
    spec: TeamTurnSpec,
    ctx: ResponseTurnContext,
    *,
    sinks: TurnSinks,
) -> AsyncIterator[TeamStreamChunk]:
    """Stream one team turn as a live document: a header, one section per member, and the leader's consensus.

    The document is rebuilt as events arrive, its members in the configured order. ``ctx`` carries the turn's
    inputs (``prompt`` is the team's message); this entry refines its ``entity_label`` to the materialized team label
    and appends the knowledge-availability enrichment before the turn runs.
    """
    config = spec.orchestrator.config
    assert config is not None

    @contextmanager
    def turn_scope() -> Iterator[None]:
        with (
            live_config_context(lambda: spec.orchestrator.config),
            team_ai_policy_scope(config, spec.agent_names, team_name=spec.configured_team_name),
        ):
            yield

    return context_bound_async_stream(
        context_factory=turn_scope,
        stream_factory=lambda: _team_response_stream(spec, ctx, config, sinks),
    )


async def _team_response_stream(
    spec: TeamTurnSpec,
    ctx: ResponseTurnContext,
    config: Config,
    sinks: TurnSinks,
) -> AsyncIterator[TeamStreamChunk]:
    turn = await _team_turn(spec, ctx, config)
    if isinstance(turn, FailedReply):
        # A turn whose members cannot run ran nothing to record; its message and this reply stay in the thread.
        model_label, provider = model_error_labels(sinks.active_model() if sinks.active_model is not None else None)
        info = describe_reply_error(
            turn.error,
            runtime_paths=spec.orchestrator.runtime_paths,
            model_label=model_label,
            provider=provider,
        )
        reply_text = info.summary.strip() if turn.text.strip() else ""
        error_info = info.to_wire(fallback=reply_text)
        publish_error_run_metadata(sinks, error_info=error_info)
        yield FailedReply(reply_text, turn.error)
        return

    if sinks.model_call_budget is None:
        limit = config.resolve_scope(turn.configured_team_name).max_model_calls_per_turn
        sinks = replace(sinks, model_call_budget=ModelCallBudget(limit))

    def unexpected_error_text(error: Exception) -> str:
        active = sinks.active_model() if sinks.active_model is not None else None
        return turn.failure_reply(error, active_model=active)[0]

    adapter = TurnAdapter[TeamStreamChunk](
        load_scope=turn.load_scope,
        run_attempt=partial(turn.run_attempt, on_model_resolved=sinks.on_model_resolved, live_ai_run=sinks.live_ai_run),
        make_text_chunk=lambda text: text,
        user_message=ctx.prompt,
        unexpected_error_text=unexpected_error_text,
    )
    response_stream = stream_response_turn(
        turn.ctx,
        adapter,
        sinks,
        continuation=turn.initial_continuation(),
        runtime_paths=turn.runtime_paths,
    )
    # Close the driver generator deterministically when this wrapper unwinds so
    # its cleanup does not wait for event-loop async-generator finalization.
    async with aclosing(response_stream) as closing_stream:
        async for chunk in closing_stream:
            yield chunk


__all__ = [
    "TeamStreamChunk",
    "TeamTurnSpec",
    "detached_team_cost_usd",
    "detached_team_events",
    "detached_team_token_counts",
    "team_response_stream",
]
