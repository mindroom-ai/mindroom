# Adapted from Agno (https://github.com/agno-agi/agno), Copyright 2025-2026 Agno Inc., Apache License 2.0; modified by MindRoom.
"""The request and tool loop shared by agents, team leaders, and skill reviews.

One iteration sends the live message list to the model, appends the assistant message it answers with, runs the
tool calls it requested, and appends their results; the loop ends when the model answers without tool calls and no
hook continues, when a tool stops it, when the run waits for a decision, when a hook ends it, when the request cap
is reached, or when the model keeps calling a tool the loop refused because it keeps failing. A resume enters the
loop with the paused batch's decided calls, which it answers as the rest of that batch before any request. A run
waits for a decision when a call of its own paused, or when a tool left an unresolved requirement on the record, as
a team leader's delegation does for a paused member.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, Protocol

from mindroom.agent_loop.output_limit import cut_off_tool_answers
from mindroom.agent_loop.tools import (
    PlannedCall,
    PreparedTools,
    RefusedCall,
    answered_tool_batch,
    clear_tool_call_arguments,
    count_tool_failures,
    count_tool_refusals,
    decline_planned_call,
    dispatch_tool_calls,
    failing_tool_stop_text,
    ignored_refusal,
    media_follow_up,
    plan_tool_batch,
    skip_later_stages,
    tool_result_message,
)
from mindroom.background_tasks import run_coroutine_until_complete, wait_for_future_until_complete
from mindroom.llm.errors import (
    ContextWindowExceeded,
    ModelOutputLimitError,
    ModelSafeguardRefusal,
    ProviderError,
    RequiredInputUnavailableError,
    incomplete_stream_error,
    incomplete_turn_error,
)
from mindroom.llm.events import ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.live_vision import LiveVision, live_tool_scope
from mindroom.llm.message_meta import MessageMeta, ModelProvenance
from mindroom.llm.messages import Message
from mindroom.llm.provider import (
    ModelRequest,
    ModelSelected,
    ProviderCallSink,
    ReasoningDelta,
    ReasoningReset,
    SteerableCommit,
    StreamProgress,
    StreamTracker,
    TextDelta,
    TurnCompleted,
    UsageReported,
    VideoReadBudget,
    answering_identity,
    commits_attempt,
)
from mindroom.llm.request_identity import RequestDigestMemo, request_prefixes
from mindroom.llm.runs import (
    RUN_LOOP_STOP_DETAIL,
    RUN_LOOP_STOP_REASON,
    RunRecord,
    RunRequirement,
    SettledTool,
    joined_texts,
)
from mindroom.logging_config import get_logger
from mindroom.native_compaction import native_replay
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.context_scope import turn_disallows_tools
from mindroom.tool_system.video_snapshots import VideoSnapshotBudget
from mindroom.turn_restrictions import NO_TOOLS_DENIAL_MESSAGE
from mindroom.usage.storage import carry_request_usage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping, Sequence

    from mindroom.agent_loop.spec import RunContext
    from mindroom.agent_loop.tools import NestedToolHost, ToolBatch
    from mindroom.llm.provider import ModelIdentity, ModelProvider, StopReason, StreamEvent, ToolSpec
    from mindroom.llm.runs import AnyRunRecord, ToolExecution
    from mindroom.llm.usage import MessageMetrics, ProviderCall, RunMetrics
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.tool_function import ToolFunction

logger = get_logger(__name__)

# Every tool-calling request spends at least one budgeted call, so a run within its budget needs at most budget + 1
# requests; one more lets the model answer after its first refused batch.
_EXTRA_MODEL_REQUESTS = 2
# The per-run request settings of callers that have none; the loop fills ``messages`` and ``tools`` per request.
EMPTY_REQUEST = ModelRequest(messages=())


type LoopStopReason = Literal["max_model_calls", "max_tool_calls", "interrupted"]


@dataclass(slots=True)
class ModelCallBudget:
    """Count logical model requests across the runs of one response turn."""

    limit: int | None = None
    started: int = 0
    stop_reason: LoopStopReason | None = None

    @property
    def _exhausted(self) -> bool:
        """Whether starting another request would exceed the turn's limit."""
        return self.limit is not None and self.started >= self.limit

    def _start_request(self) -> int:
        """Charge a logical request before dispatch and return the new total."""
        self.started += 1
        return self.started

    @property
    def stops_response(self) -> bool:
        """Whether a caller stop, rather than the loop's tool guard, ends the response itself."""
        return self.stop_reason in ("max_model_calls", "interrupted")

    def stop_if_exhausted(self, *, entity: str | None) -> bool:
        """Report once when the budget prevents another request, preserving any earlier caller stop."""
        if not self.stops_response and self._exhausted:
            self.stop_reason = "max_model_calls"
            logger.warning("model_call_limit_reached", entity=entity, budget=self.limit, calls=self.started)
        return self.stops_response


@dataclass
class LoopState:
    """What a loop hook sees and may change during a run.

    ``messages`` is the live list the loop sends and appends to, so a hook rewrites it in place; ``offered`` holds the
    functions that answer the run's calls; ``tools`` are the definitions this request offers, which start as the
    offered functions' own and which a hook may extend (the wait budget job admission accepts); ``record`` is the
    running run, whose tool executions, paused ones included, the loop fills as it goes; ``request_template`` carries
    the per-run request settings, which a hook may replace for the rest of the run (mid-turn compaction turning the
    provider's compaction off after it compacted as text).
    """

    messages: list[Message]
    offered: PreparedTools
    tools: tuple[ToolSpec, ...]
    run: RunContext
    record: AnyRunRecord
    request_index: int
    request_template: ModelRequest
    no_tools: bool = False
    max_tool_calls_per_turn: int | None = None
    model_call_budget: ModelCallBudget | None = None
    # Input included in request sizing but not yet observed by a lead request.
    staged_message_ids: set[str] = field(default_factory=set)
    started_monotonic: float | None = None
    last_request_rewritten: bool = False
    video_snapshots: VideoSnapshotBudget = field(init=False)

    def __post_init__(self) -> None:
        """Bound the snapshots in the live run, including any carried over from a pause."""
        self.video_snapshots = VideoSnapshotBudget(self.messages)

    @property
    def history_messages(self) -> Sequence[Message]:
        """Messages eligible for summaries or checkpoints, without unsent input."""
        if not self.staged_message_ids:
            return self.messages
        return [message for message in self.messages if message.id not in self.staged_message_ids]

    @property
    def can_request(self) -> bool:
        """Whether another request fits this run's request cap."""
        return self._request_limit is None

    @property
    def request_limit(self) -> LoopStopReason | None:
        """The reason a continuation would be denied, if any."""
        return self._request_limit

    @property
    def _request_limit(self) -> LoopStopReason | None:
        """Which budget prevents another request, if any."""
        if self.model_call_budget is not None and self.model_call_budget._exhausted:
            return "max_model_calls"
        limit = self.max_tool_calls_per_turn
        return "max_tool_calls" if limit is not None and self.request_index >= limit + _EXTRA_MODEL_REQUESTS else None

    @property
    def has_tool_budget(self) -> bool:
        """Whether the run can admit another tool call, including nested calls in its count."""
        limit = self.max_tool_calls_per_turn
        return limit is None or self.record.counted_tool_calls < limit

    def request(self, messages: Sequence[Message] | None = None) -> ModelRequest:
        """Return the request the loop sends with ``messages``, the live messages unless given."""
        sent = self.messages if messages is None else messages
        request = replace(self.request_template, messages=tuple(sent), tools=self.tools)
        return request.without_tools() if self.no_tools else request


@dataclass(frozen=True, slots=True)
class SendRequest:
    """Send the request with the live messages as the hooks left them."""


@dataclass(frozen=True, slots=True)
class EndRun:
    """End the loop before this request, as a completed run with the text produced so far."""

    reason: LoopStopReason | None = None


@dataclass(frozen=True, slots=True)
class PassText:
    """Leave the continuation decision to the next hook."""


@dataclass(frozen=True, slots=True)
class ContinueText:
    """Request another answer, optionally appending a notice or requiring the optional-input hook to supply input."""

    notice: Message | None = None
    requires_optional_input: bool = False


@dataclass(frozen=True, slots=True)
class StopText:
    """End the run without consulting later continuation hooks."""

    reason: LoopStopReason | None = None


type TextContinuation = PassText | ContinueText | StopText
type RequestDecision = SendRequest | EndRun
type BeforeRequestHook = Callable[[LoopState], Awaitable[RequestDecision]]
type RewriteRequestHook = Callable[[LoopState, ModelRequest], Awaitable[ModelRequest]]
type OptionalInputHook = Callable[[LoopState], Awaitable[Message | None]]
type AfterTurnHook = Callable[[LoopState, ModelRequest, Message], Awaitable[None]]
type ContinueAfterTextHook = Callable[[LoopState, TurnCompleted], Awaitable[TextContinuation]]
type RewriteToolCalls = Callable[[list[dict[str, Any]], Mapping[str, ToolFunction]], list[dict[str, Any]]]
type AnswerToolCalls = Callable[[Sequence[Message], StopReason | None], list[Message] | None]
type RetryEmptyOutput = Callable[[Sequence[Message]], Message | None]
type PlanToolBatchHook = Callable[[LoopState, ToolBatch], Awaitable[ToolBatch]]
type AfterPartialDispatchHook = Callable[[LoopState, Sequence[Message]], Awaitable[None]]
type BeforeDispatchHook = Callable[[LoopState, Sequence[PlannedCall]], Awaitable[None]]
type AfterToolBatchHook = Callable[[list[Message], Sequence[Message]], Awaitable[bool | None]]
type TurnProgressHook = Callable[[LoopState], None]


class LoopEndHook(Protocol):
    """Observe the live messages and record before the caller persists them."""

    def __call__(
        self,
        messages: list[Message],
        record: AnyRunRecord,
        run: RunContext,
        /,
        *,
        paused: bool,
        interrupted: bool,
        results_unsent: bool,
    ) -> None:
        """Settle any state left by the loop."""


@dataclass(frozen=True, slots=True)
class StreamSteerHook:
    """Wait without side effects, confirm a winning steer, then save its usage separately from history."""

    wait: Callable[[], Awaitable[object]]
    confirm: Callable[[], bool]
    record_aborted_usage: Callable[[AnyRunRecord, Sequence[Message]], None]


class TurnLoopControl(Protocol):
    """Control a caller-owned response at safe loop boundaries."""

    async def before_compaction(self, state: LoopState) -> RequestDecision:
        """Stage updates so request preparation includes them."""

    async def continue_after_text(self, state: LoopState, turn: TurnCompleted, /) -> TextContinuation:
        """Decide whether there is more input to read after a text reply."""

    def stream_steer(self) -> StreamSteerHook:
        """Watch for a pre-output interrupt while streaming."""

    def is_interrupted(self) -> bool:
        """Whether the caller asked this turn to stop."""

    def request_started(self) -> None:
        """Acknowledge the updates included in the dispatched request."""

    def discard_unsent(self) -> None:
        """Remove staged but unsent updates before persisting the attempt."""

    def settle(self) -> None:
        """Stop accepting changes once the response no longer needs another attempt."""


@dataclass(frozen=True, slots=True, kw_only=True)
class LoopHooks:
    """The extension points of one loop, each fired at a fixed stage.

    - ``before_request``: awaited in order before every model request, after the request cap; a hook may rewrite
      ``state.messages`` in place (mid-turn compaction), append to them (the approval receipt), or end the loop
      (participation, the skill review's budget).
    - ``rewrite_request``: replaces only the outgoing request, never the live transcript.
    - ``optional_input``: after request preparation, load a message for this request only. It enters replay only
      if the answering route included it and produced text or tool calls.
    - ``stream_steer``: resolves the active reply's hook per request; it may end the loop before the stream commits.
    - ``after_turn``: awaited in order with the loop state (whose messages end with the accepted assistant message),
      the request that produced it, and that message, before loop exit or after a tool batch is recorded but before
      dispatch. A tool-only reply discarded on interruption is not accepted by this hook.
    - ``continue_after_text``: awaited after an accepted turn without tool calls. The first decision other than
      ``PassText`` wins; without ``ContinueText`` and room for another request the loop ends.
    - ``answer_tool_calls``: sees the live messages, which end with an assistant message that requests tools,
      together with the turn's stop reason; when it returns result messages, one per call in call order, they answer
      the batch in place of running it, and each call is recorded and announced as a failed call (the output-limit
      policy).
    - ``retry_empty_output``: sees the request messages, without an appended assistant response, and may return a
      runtime notice to correct an output-limit stop with no text or calls. Without a notice, the stop raises
      ``ModelOutputLimitError``.
    - ``rewrite_tool_calls``: rewrites an assistant message's tool calls before they are resolved to functions
      (portable tool search), preserving call order; the rewritten calls are what the message stores.
    - ``plan_tool_batch``: awaited after admission and before recording or checkpointing the batch. It may decline
      admitted calls or assign them execution stages; a batch answered wholesale or resumed does not run it.
    - ``before_dispatch``: awaited with the loop state, whose messages end with the batch's assistant message and
      whose record holds the batch's executions, and the planned calls before any call of the batch runs (minimal
      mode's checkpoint of the batch); a resume awaits it with each approved call before that call runs.
    - ``after_partial_dispatch``: awaited with the loop state and results observed so far while peers or later stages
      remain. Peers can keep updating the live record while the hook waits.
    - ``tool_middleware``: wraps every tool call the loop executes, outermost first (job admission, the hook bridge).
    - ``after_tool_batch``: awaited in order with the live messages and the batch's result messages after the
      results and any media follow-up are appended, before the loop continues; a batch that stops the run, by a
      result or by calling again a tool refused for failing, runs none (queued-message and job notices). A hook that
      returns True ends the loop normally after this batch, without another request, and the hooks after it do not
      run; a batch that paused still ends paused. None or False continues.
    - ``on_resume_entry``: awaited in order by a resume with the live messages and the decided calls' results after
      they are appended, before the loop continues; a resumed batch that stops the run runs none. Its hooks return as
      ``after_tool_batch`` hooks do.
    - ``on_usage_updated``: called synchronously whenever the run's live usage, answering model, or recorded tool
      calls change — on mid-request ``UsageReported`` events (with a non-mutating projected state), after a completed
      turn is accepted, after a tool batch is recorded, and after a cut-off request's usage is kept. Errors raised by
      this telemetry hook are logged and ignored so they never disrupt a run.
    - ``on_login_fallback``: reports the selected model once its login fallback actually completed a model turn.
    - ``on_loop_end``: called on exit, including cancellation or stream closure, before persistence. Receives the live
      messages, record, and run, with flags for pauses, interruptions, and whether trailing results are still unsent.
    """

    before_request: tuple[BeforeRequestHook, ...] = ()
    rewrite_request: RewriteRequestHook | None = None
    optional_input: OptionalInputHook | None = None
    live_vision: LiveVision | None = None
    stream_steer: Callable[[], StreamSteerHook | None] | None = None
    after_turn: tuple[AfterTurnHook, ...] = ()
    continue_after_text: tuple[ContinueAfterTextHook, ...] = ()
    answer_tool_calls: AnswerToolCalls | None = None
    retry_empty_output: RetryEmptyOutput | None = None
    rewrite_tool_calls: RewriteToolCalls | None = None
    plan_tool_batch: PlanToolBatchHook | None = None
    before_dispatch: BeforeDispatchHook | None = None
    after_partial_dispatch: AfterPartialDispatchHook | None = None
    tool_middleware: tuple[ToolMiddleware, ...] = ()
    after_tool_batch: tuple[AfterToolBatchHook, ...] = ()
    on_resume_entry: tuple[AfterToolBatchHook, ...] = ()
    on_usage_updated: TurnProgressHook | None = None
    on_login_fallback: Callable[[ModelSelected], None] | None = None
    on_loop_end: LoopEndHook | None = None
    model_call_budget: ModelCallBudget | None = None
    turn_control: TurnLoopControl | None = None


NO_HOOKS = LoopHooks()


@dataclass(frozen=True, slots=True, kw_only=True)
class LoopEnded:
    """The loop's last event; ``paused`` says a call waits for a decision, so the run is paused rather than complete."""

    paused: bool
    stop_reason: LoopStopReason | None = None


type LoopEvent = TextDelta | ReasoningDelta | ReasoningReset | ToolStarted | ToolProgress | ToolCompleted | LoopEnded


@dataclass
class _Progress:
    """What one loop accumulates across its iterations."""

    text_parts: list[str] = field(default_factory=list)
    paused: bool = False
    stopped: bool = False


def _delivered_messages(request: ModelRequest, answer: Message, reset_scope: str | None) -> Iterator[Message]:
    # Fallback and encrypted replay recovery send the full history instead of the checkpoint.
    if (native := request.native_compaction) is not None and not (
        request.strip_encrypted_replay or answer.meta.encrypted_replay_reset or answer.meta.fallback_model
    ):
        yield from native_replay(request.messages, native.route, reset_scope=reset_scope).messages
    else:
        yield from request.messages


async def run_model_loop(  # noqa: C901, PLR0912, PLR0915
    model: ModelProvider,
    messages: list[Message],
    tools: PreparedTools,
    *,
    record: AnyRunRecord,
    run: RunContext,
    hooks: LoopHooks,
    max_tool_calls_per_turn: int | None,
    request_template: ModelRequest,
    resumed: Sequence[RunRequirement] | None = None,
    nested_host: NestedToolHost | None = None,
    started_monotonic: float | None = None,
) -> AsyncIterator[LoopEvent]:
    """Request, run the requested tools, and repeat until the run completes or pauses; ``LoopEnded`` comes last.

    ``messages`` is the list the run stores from: every assistant and tool message is appended to it.
    ``record`` collects the loop's text as ``content`` (a resumed run's carried text, the loop's request texts, and
    the line ending a run for a failing tool, a blank line apart), its tool executions, paused ones included, and its
    usage, in the metrics the record must carry.
    ``request_template`` carries the per-run request settings; its messages and tools are replaced per request.
    ``resumed`` makes the loop a resume's: the requirements the resume decided, which it answers first, in order, as
    the rest of the paused batch; None for a fresh run.
    Provider errors, tool-call errors other than a tool's own exception, and cancellation propagate after the
    usage a cut-off request already reported is recorded on an assistant message, exactly once.
    """
    identity = model.identity
    metrics = record.metrics
    assert metrics is not None
    workflow_run_id = (record.metadata or {}).get("workflow_run_id")
    no_tools = turn_disallows_tools()
    if no_tools:
        tools = PreparedTools(functions={})
    digest_memo = RequestDigestMemo()
    state = LoopState(
        messages=messages,
        offered=tools,
        tools=tools.specs(),
        run=run,
        record=record,
        request_index=0,
        no_tools=no_tools,
        request_template=replace(
            request_template,
            _request_digest_memo=digest_memo,
            rejected_inline_files={},
            _video_budget=VideoReadBudget(),
            provider_call_sink=ProviderCallSink(
                record=record.provider_calls.append,
                run_id=record.run_id,
                parent_run_id=record.parent_run_id,
                workflow_run_id=workflow_run_id if isinstance(workflow_run_id, str) else None,
            ),
        ),
        max_tool_calls_per_turn=max_tool_calls_per_turn,
        model_call_budget=hooks.model_call_budget,
        started_monotonic=started_monotonic,
    )
    progress = _Progress()
    calls_at_last_answer = record.model_calls
    control = hooks.turn_control
    stop_reason: LoopStopReason | None = None
    earlier_prose = False
    retry_notice: Message | None = None
    continuation: ContinueText | None = None
    refused_routes: set[str] = set()
    completed = False
    try:
        if resumed is not None:
            async for event in _answer_resumed(resumed, state, progress, hooks, nested_host):
                yield event
        while not (progress.stopped or progress.paused):
            with _stage_retry_notice(state, retry_notice):
                decision = await _before_request(hooks, state)
                if isinstance(decision, EndRun):
                    stop_reason = decision.reason
                    break
                request = state.request()
                if hooks.rewrite_request is not None:
                    rewritten = await hooks.rewrite_request(state, request)
                    state.last_request_rewritten = rewritten is not request
                    request = rewritten
                # Only the lead request, never sizing, compaction, helpers or a resumed batch.
                if (
                    hooks.live_vision is not None
                    and not state.request_index
                    and resumed is None
                    and model.capabilities.live_screen
                    and not request.compact_on_demand
                    # Never replace an already sized checkpoint with a longer canonical prefix.
                    and (
                        request.native_compaction is None
                        or native_replay(
                            request.messages,
                            request.native_compaction.route,
                        ).boundary
                        == -1
                    )
                ):
                    request = replace(request, live_vision=hooks.live_vision, native_compaction=None)
                requires_input = continuation is not None and continuation.requires_optional_input
                if hooks.optional_input is not None and (extra := await hooks.optional_input(state)) is not None:
                    request = replace(
                        request,
                        messages=(*request.messages, extra),
                        optional_tail_id=extra.id,
                        requires_optional_tail=requires_input,
                    )
                elif requires_input:
                    break
                if _interrupted(hooks):
                    break
                started_prose = False
                steer = (
                    control.stream_steer()
                    if control is not None
                    else hooks.stream_steer()
                    if hooks.stream_steer
                    else None
                )
                retrying_without_tail = False
                while True:
                    attempt_refused_routes = set(refused_routes)
                    tracker = StreamTracker(identity)
                    turn: _TurnResult | None = None
                    events = _stream_turn(
                        model,
                        replace(request, refused_routes=attempt_refused_routes),
                        state,
                        tracker,
                        hooks,
                        steer=steer,
                        retry_notice=retry_notice,
                        retrying_without_tail=retrying_without_tail,
                    )
                    async with closing_async_stream(events):
                        async for streamed in events:
                            # _stream_turn settles usage until it hands off the turn, then _accept_turn counts it.
                            if isinstance(streamed, TextDelta) and streamed.text and not started_prose:
                                started_prose = True
                                yield replace(streamed, separate=True) if earlier_prose else streamed
                            elif isinstance(streamed, TextDelta | ReasoningDelta | ReasoningReset):
                                yield streamed
                            else:
                                turn = streamed
                    if not isinstance(turn, _RetryWithoutOptionalInput):
                        refused_routes = attempt_refused_routes
                        break
                    if _interrupted(hooks):
                        turn = _StoppedBeforeOutput()
                        break
                    # Retry the prepared request without keeping refusals observed with the optional input.
                    request = request.without_optional_tail()
                    retrying_without_tail = True
            if isinstance(turn, _StoppedBeforeOutput):
                break
            if isinstance(turn, _RetryEmptyOutput):
                retry_notice = turn.notice
                continue
            assert turn is not None
            retry_notice = None
            continuation = None
            if request.live_vision is not None and turn.live_image_received:
                request.live_vision.received = True
            message = turn.message
            earlier_prose = earlier_prose or started_prose or bool(message.get_content_string().strip())
            if turn.omitted_optional_tail:
                request = request.without_optional_tail()
            if not await _accept_response(state, progress, tracker, hooks, request, message, steer):
                break
            calls_at_last_answer = record.model_calls
            if not message.tool_calls:
                if turn.stop_reason in ("output_limit", "incomplete", "content_filter", "refusal"):
                    record.metadata = {**(record.metadata or {}), RUN_LOOP_STOP_REASON: turn.stop_reason}
                elif (
                    turn.stop_reason in (None, "end")
                    and record.metadata is not None
                    and message.meta.cut_off_text is None
                    and message.authored_text().strip()
                ):
                    record.metadata.pop(RUN_LOOP_STOP_REASON, None)
                    record.metadata.pop(RUN_LOOP_STOP_DETAIL, None)
                next_step = await _continue_after_text(hooks, state, turn)
                if isinstance(next_step, StopText):
                    stop_reason = next_step.reason
                    break
                continuation = next_step
                continue
            # From here the batch is admitted and settles even if interrupted during its work.
            batch_events = _run_tool_batch(
                turn,
                state,
                progress,
                hooks,
                request,
                nested_host,
                reset_scope=(tracker.capabilities or model.capabilities).replay_reset_scope,
            )
            # A batch yields while some of its calls still run, so a consumer that closes the run closes the batch too,
            # which stops those calls before the run stores its record.
            async with closing_async_stream(batch_events):
                async for event in batch_events:
                    yield event
        if not progress.paused and _interrupted(hooks):
            stop_reason = "interrupted"
        if state.model_call_budget is not None:
            state.model_call_budget.stop_reason = stop_reason
        completed = True
    finally:
        digest_memo.close()
        # Settle before the caller persists the record, even when the stream is cancelled or closed.
        # A dispatched request can end without appending an assistant message (for example after Steer).
        results_unsent = record.model_calls == calls_at_last_answer
        if results_unsent and continuation is not None and continuation.notice is not None:
            messages[:] = [message for message in messages if message is not continuation.notice]
        try:
            if any(isinstance(tool, SettledTool) for tool in record.tools or ()):
                await run_coroutine_until_complete(_restore_tool_executions(record))
        except asyncio.CancelledError:
            # Restoration drains before propagating Stop, but the run will no longer be saved as paused.
            completed = False
            raise
        finally:
            if hooks.on_loop_end is not None:
                hooks.on_loop_end(
                    messages,
                    record,
                    run,
                    paused=completed and progress.paused,
                    interrupted=not completed or stop_reason == "interrupted",
                    results_unsent=results_unsent,
                )
    yield LoopEnded(paused=progress.paused, stop_reason=stop_reason)


async def _restore_tool_executions(record: AnyRunRecord) -> None:
    tools = record.tools
    assert tools is not None
    tools[:] = await asyncio.to_thread(record.editable_tools)


async def _accept_response(
    state: LoopState,
    progress: _Progress,
    tracker: StreamTracker,
    hooks: LoopHooks,
    request: ModelRequest,
    message: Message,
    steer: StreamSteerHook | None,
) -> bool:
    """Accept a completed response and check whether its tool calls may be admitted."""
    _accept_turn(message, state, progress, tracker)
    if hooks.on_login_fallback is not None and tracker.login_fallback is not None:
        hooks.on_login_fallback(tracker.login_fallback)
    _notify_usage_updated(hooks, state)
    if message.tool_calls and _interrupted(hooks):
        if (prose := _discard_unstarted_batch(state, message, steer)) is not None:
            await _after_turn(hooks, state, request, prose)
        return False
    if not message.tool_calls:
        await _after_turn(hooks, state, request, message)
    return True


def _discard_unstarted_batch(state: LoopState, message: Message, steer: StreamSteerHook | None) -> Message | None:
    """Keep the prose but never replay calls that did not get answers."""
    prose = message.get_content_string()
    # Native replay payloads may embed tool calls even when the normalized field is cleared.
    position = next(i for i in reversed(range(len(state.messages))) if state.messages[i] is message)
    if prose.strip():
        kept = state.messages[position] = Message(
            role="assistant",
            content=prose,
            id=message.id,
            metrics=message.metrics,
            meta=MessageMeta(
                model=message.meta.model,
                aggregate_usage=message.meta.aggregate_usage,
                portable_replay=True,
            ),
        )
        return kept
    state.messages.pop(position)
    if steer is not None:
        steer.record_aborted_usage(state.record, (message,))
    else:
        carry_request_usage(state.record, (message,))
    return None


def _end_for_failing_tool(tool_name: str, state: LoopState, progress: _Progress) -> TextDelta:
    """End the run for ``tool_name``: log it, add the line saying why to its content, and return that line's delta."""
    record = state.record
    tool = record.failing_tools[tool_name]
    logger.warning("failing_tool_ended_run", entity=_entity(record), tool_name=tool_name)
    text = failing_tool_stop_text(tool_name, tool)
    record.metadata = {**(record.metadata or {}), RUN_LOOP_STOP_REASON: "failing_tool", RUN_LOOP_STOP_DETAIL: text}
    _add_text(text, state, progress)
    return TextDelta(text)


def _add_text(text: str, state: LoopState, progress: _Progress) -> None:
    """Add ``text`` to the run's content: the text a resumed run carried from its pause and the loop's texts so far."""
    progress.text_parts.append(text)
    state.record.content = joined_texts([state.record.carried_content or "", *progress.text_parts])


def _interrupted(hooks: LoopHooks) -> bool:
    return hooks.turn_control is not None and hooks.turn_control.is_interrupted()


@contextmanager
def _stage_retry_notice(state: LoopState, notice: Message | None) -> Iterator[None]:
    """Size a correction with the next request, but omit it from replay if that request never starts."""
    if notice is not None:
        state.messages.append(notice)
        state.staged_message_ids.add(notice.id)
    try:
        yield
    finally:
        if notice is not None and notice.id in state.staged_message_ids:
            state.staged_message_ids.remove(notice.id)
            state.messages[:] = [message for message in state.messages if message.id != notice.id]


async def _before_request(hooks: LoopHooks, state: LoopState) -> RequestDecision:
    """Apply request limits and interruption before invoking pre-request hooks."""
    if _interrupted(hooks):
        return EndRun("interrupted")
    if (limit := state._request_limit) is not None:
        if limit == "max_tool_calls":
            logger.warning(
                "tool_call_limit_reached",
                entity=_entity(state.record),
                budget=state.max_tool_calls_per_turn,
                model_requests=state.request_index,
            )
        elif limit == "max_model_calls":
            budget = state.model_call_budget
            assert budget is not None
            budget.stop_if_exhausted(entity=_entity(state.record))
        return EndRun(limit)
    for hook in hooks.before_request:
        decision = await hook(state)
        if isinstance(decision, EndRun):
            return decision
        if _interrupted(hooks):
            return EndRun("interrupted")
    return SendRequest()


async def _continue_after_text(hooks: LoopHooks, state: LoopState, turn: TurnCompleted) -> ContinueText | StopText:
    if _interrupted(hooks):
        return StopText()
    for hook in hooks.continue_after_text:
        decision = await hook(state, turn)
        if isinstance(decision, PassText):
            continue
        if isinstance(decision, ContinueText):
            limit = state._request_limit
            if limit == "max_tool_calls":
                return StopText()
            # Let the request boundary report a model budget stop without appending an unsent notice.
            if decision.notice is not None and limit is None:
                state.messages.append(decision.notice)
        return decision
    return StopText()


def _notify_usage_updated(hooks: LoopHooks, state: LoopState) -> None:
    """Invoke ``hooks.on_usage_updated`` defensively so telemetry errors never disrupt a run."""
    if hooks.on_usage_updated is None:
        return
    try:
        hooks.on_usage_updated(state)
    except Exception:
        logger.warning("usage_progress_hook_failed", entity=_entity(state.record), exc_info=True)


def _notify_in_flight_usage(
    hooks: LoopHooks,
    state: LoopState,
    tracker: StreamTracker,
    received: MessageMetrics,
    in_flight_call: ProviderCall | None,
) -> None:
    """Project one mid-request usage report and forward it defensively."""
    if hooks.on_usage_updated is None:
        return
    try:
        hooks.on_usage_updated(_in_flight_state(state, tracker, received, in_flight_call))
    except Exception:
        logger.warning("usage_progress_hook_failed", entity=_entity(state.record), exc_info=True)


def _in_flight_state(
    state: LoopState,
    tracker: StreamTracker,
    received: MessageMetrics,
    in_flight_call: ProviderCall | None,
) -> LoopState:
    """Return a non-mutating ``LoopState`` snapshot projecting one mid-request usage report."""
    assert state.record.metrics is not None
    projected_metrics = deepcopy(state.record.metrics)
    for prior_identity, prior_metrics in tracker.prior_usage:
        _count_request(projected_metrics, prior_metrics, prior_identity)
    _count_request(projected_metrics, received, tracker.identity)
    projected_record = replace(
        state.record,
        metrics=projected_metrics,
        # Prefer a settled snapshot if the same attempt is already in the sink.
        provider_calls=(
            [in_flight_call, *state.record.provider_calls] if in_flight_call else state.record.provider_calls
        ),
        model=tracker.identity.id,
        model_provider=tracker.identity.provider,
        model_name=tracker.model_name if tracker.model_name is not None else state.record.model_name,
    )
    projected_messages = list(state.messages)
    if not tracker.reported.sums_attempts:
        projected_messages.append(
            Message(
                role="assistant",
                metrics=received,
                meta=MessageMeta(
                    model=ModelProvenance(tracker.identity.id, tracker.identity.provider),
                    aggregate_usage=False,
                ),
            ),
        )
    return replace(state, record=projected_record, messages=projected_messages)


async def _after_turn(hooks: LoopHooks, state: LoopState, request: ModelRequest, message: Message) -> None:
    """Run the post-turn hooks in order after one completed model turn has been accepted."""
    if request.optional_tail_id is not None and (message.tool_calls or message.get_content_string().strip()):
        state.messages.insert(-1, request.messages[-1])
    for hook in hooks.after_turn:
        await hook(state, request, message)


def _accept_turn(
    message: Message,
    state: LoopState,
    progress: _Progress,
    tracker: StreamTracker,
) -> None:
    """Record one finished request: the assistant message, its usage, and its text as the run's content so far."""
    metrics = state.record.metrics
    assert metrics is not None
    for prior_identity, prior_metrics in tracker.prior_usage:
        _count_request(metrics, prior_metrics, prior_identity)
    state.messages.append(message)
    answered = answering_identity(message, tracker.identity)
    _stamp_answering_model(state.record, answered, tracker.model_name)
    _count_request(metrics, message.metrics, answered)
    state.request_index += 1
    if message.content is not None:
        _add_text(message.get_content_string(), state, progress)


async def _run_tool_batch(
    turn: TurnCompleted,
    state: LoopState,
    progress: _Progress,
    hooks: LoopHooks,
    request: ModelRequest,
    nested_host: NestedToolHost | None,
    *,
    reset_scope: str | None,
) -> AsyncIterator[ToolStarted | ToolProgress | ToolCompleted | TextDelta]:
    """Answer one assistant message's tool calls with what ``answer_tool_calls`` gives, else plan and run them.

    Either way every call is recorded and its start announced in call order; an uninterrupted batch answers in the
    same order. Refused calls' completions are announced next, since their answers already exist. Calls that run
    announce completion as they finish, so a stop that cuts the batch short finds each finished call recorded.
    """
    message = turn.message
    assert message.tool_calls
    record = state.record
    answers = _tool_batch_answers(turn, state, hooks.answer_tool_calls)
    if answers is not None:
        batch = answered_tool_batch(answers)
    else:
        if hooks.rewrite_tool_calls is not None:
            message.tool_calls = hooks.rewrite_tool_calls(message.tool_calls, state.offered.functions)
        batch = plan_tool_batch(
            message.tool_calls,
            state.offered.functions,
            calls_so_far=record.counted_tool_calls,
            max_tool_calls_per_turn=state.max_tool_calls_per_turn,
            entity=_entity(record),
            failing_tools=record.failing_tools,
            definitions=request.tools,
        )
        message.tool_calls = [
            clear_tool_call_arguments(call)
            if isinstance(planned_call, RefusedCall) and planned_call.malformed_arguments
            else call
            for call, planned_call in zip(message.tool_calls, batch.calls, strict=True)
        ]
        if hooks.plan_tool_batch is not None and batch.planned:
            batch = await _plan_with_hook(hooks.plan_tool_batch, state, batch)
    _record_batch(record, batch)
    await _after_turn(hooks, state, request, message)
    _notify_usage_updated(hooks, state)
    planned = batch.planned
    if hooks.before_dispatch is not None:
        await hooks.before_dispatch(state, planned)
    for call in batch.calls:
        yield ToolStarted(call.execution.call)
    for call in batch.calls:
        if isinstance(call, RefusedCall):
            yield ToolCompleted(call.execution.call)
    executed: list[Message] = []
    reader = state.run.tool_output_reader
    live = (
        reader.expose_live(_delivered_messages(request, message, reset_scope))
        if reader is not None and planned
        else nullcontext()
    )
    waves = _dispatch_waves(planned, state, hooks, executed)
    with live, live_tool_scope(request.live_vision, received=turn.live_image_received):
        async with closing_async_stream(waves):
            async for event in waves:
                yield event
    # Only calls that ran tell whether their tools work, in call order whatever order they finished in.
    _count_batch_failures(
        record,
        (call.execution for call in planned if call.answer is not None),
        nested_host,
        batch.refused_for_failures,
    )
    progress.paused = batch.paused or _waits_for_decision(record)
    async for event in _settle_batch(batch.answers(executed), state, progress, hooks.after_tool_batch):
        yield event


def _tool_batch_answers(
    turn: TurnCompleted,
    state: LoopState,
    answer_tool_calls: AnswerToolCalls | None,
) -> list[Message] | None:
    """Honor terminal answers even if no request remains to retry truncated calls."""
    try:
        answers = answer_tool_calls(state.messages, turn.stop_reason) if answer_tool_calls is not None else None
    except ModelOutputLimitError as exc:
        error = exc
    else:
        if (
            turn.stop_reason != "output_limit"
            or state.can_request
            or any(message.stop_after_tool_call for message in answers or ())
        ):
            return answers
        error = ModelOutputLimitError(
            "The output limit cut off this model's tool calls before completion, and no requests remain to retry.",
        )
    # Nothing was dispatched. Keep the refusal for recovery so it doesn't imply these calls may have run.
    _record_batch(state.record, answered_tool_batch(cut_off_tool_answers(turn.message)))
    raise error


async def _plan_with_hook(plan: PlanToolBatchHook, state: LoopState, batch: ToolBatch) -> ToolBatch:
    try:
        return await plan(state, batch)
    except asyncio.CancelledError:
        # The assistant message is already in history. Record this batch so recovery cannot match a reused call ID
        # to an earlier execution or treat a call we never dispatched as potentially having run.
        reason = "Tool call not executed because the run was cancelled during batch planning."
        calls = tuple(
            decline_planned_call(call, reason) if isinstance(call, PlannedCall) else call for call in batch.calls
        )
        _record_batch(state.record, replace(batch, calls=calls))
        raise


async def _dispatch_waves(
    planned: Sequence[PlannedCall],
    state: LoopState,
    hooks: LoopHooks,
    executed: list[Message],
) -> AsyncIterator[ToolProgress | ToolCompleted]:
    """Run waves serially, dispatching peers together and stopping at a wave that leaves a decision."""
    waves: dict[int, list[PlannedCall]] = {}
    for call in planned:
        waves.setdefault(call.stage, []).append(call)
    # The record already holds every native gate, including ones in later waves. Only this wave's gates and
    # requirements left by tools that ran (e.g. a delegation's paused member) can stop it.
    native_gates = {id(call.execution) for call in planned if call.execution.is_paused}
    current_stage = -1
    try:
        for stage, wave in sorted(waves.items()):
            current_stage = stage
            remaining = sum(not call.execution.is_paused for call in wave)
            finished = dispatch_tool_calls(
                wave,
                run=state.run,
                middleware=hooks.tool_middleware,
                video_snapshots=state.video_snapshots,
            )
            async with closing_async_stream(finished):
                async for item in finished:
                    if isinstance(item, ToolProgress):
                        yield item
                        continue
                    call, result = item
                    executed.append(result)
                    remaining -= 1
                    yield ToolCompleted(call.execution.call)
                    # Save separately, without changing any messages the provider reads.
                    if hooks.after_partial_dispatch is not None and (remaining or stage < max(waves)):
                        await hooks.after_partial_dispatch(state, executed)
            if any(call.execution.is_paused for call in wave) or any(
                id(req.tool_execution) not in native_gates and req.needs_confirmation
                for req in state.record.requirements
            ):
                break
        else:
            return
    except (asyncio.CancelledError, GeneratorExit):
        # Cancellation while sending an event closes the stream instead of raising inside its next pull.
        skip_later_stages(
            planned,
            current_stage,
            "Tool call not executed because the run was cancelled before this stage.",
        )
        raise

    # Release every skipped slot before yielding events so a stop cannot leave the record partially settled.
    skipped = skip_later_stages(
        planned,
        current_stage,
        "Tool call not executed because an earlier stage awaits a decision; request it again after resume.",
    )
    executed.extend(tool_result_message(execution) for execution in skipped)
    state.record.uncounted_tool_calls += len(skipped)
    for execution in skipped:
        yield ToolCompleted(execution.call)


async def _settle_batch(
    results: Sequence[Message],
    state: LoopState,
    progress: _Progress,
    hooks: Sequence[AfterToolBatchHook],
) -> AsyncIterator[TextDelta]:
    """Answer a batch whose pause ``progress`` already holds, and end the run if it ignored a refusal for failing.

    A batch that calls again a tool whose refusal the model read ends the run with the line that says why, before
    another request. A batch that paused leaves that to its resume, which ends the run once it answers the rest of the
    batch, so a model that pairs the refused tool with a delegation each time is still stopped.
    """
    ending = None if progress.paused else ignored_refusal(state.record.failing_tools)
    progress.stopped = await _answer_batch(state.messages, results, hooks, ends_run=ending is not None)
    if ending is not None:
        yield _end_for_failing_tool(ending, state, progress)


async def _answer_resumed(
    decided: Sequence[RunRequirement],
    state: LoopState,
    progress: _Progress,
    hooks: LoopHooks,
    nested_host: NestedToolHost | None,
) -> AsyncIterator[ToolStarted | ToolProgress | ToolCompleted | TextDelta]:
    """Answer the requirements a resume decided, in order, as the rest of the batch the run paused in.

    Approved calls run from their stored arguments, emit tool events, and count toward the tool failure limit.
    If the turn disables tools, approved calls report a refusal instead. Denied calls were reported at run start
    and answer with their denial note.
    """
    results: list[Message] = []
    answered: list[ToolExecution] = []
    for requirement in decided:
        execution = requirement.tool_execution
        if execution.confirmed and not state.no_tools:
            # The decision has been taken and covers the call whatever gate its function has now, so the dispatcher
            # runs it without asking again.
            function = replace(state.offered.functions[execution.tool_name], gate=None)
            execution.requires_confirmation = False
            execution.read_only = False
            planned = PlannedCall(function=function, execution=execution)
            if hooks.before_dispatch is not None:
                # Approved calls run one after another, so each is announced alone: the record then holds the
                # results of those before it.
                await hooks.before_dispatch(state, [planned])
            yield ToolStarted(execution.call)
            finished = dispatch_tool_calls(
                [planned],
                run=state.run,
                middleware=hooks.tool_middleware,
                video_snapshots=state.video_snapshots,
            )
            async with closing_async_stream(finished):
                async for item in finished:
                    if isinstance(item, ToolProgress):
                        yield item
                    else:
                        results.append(item[1])
            yield ToolCompleted(execution.call)
            answered.append(execution)
        else:
            execution.requires_confirmation = False
            if execution.confirmed:
                execution.is_error = True
                execution.result = NO_TOOLS_DENIAL_MESSAGE
                yield ToolCompleted(execution.call)
            results.append(tool_result_message(execution))
    _count_batch_failures(state.record, answered, nested_host)
    progress.paused = _waits_for_decision(state.record)
    async for event in _settle_batch(results, state, progress, hooks.on_resume_entry):
        yield event


def _count_batch_failures(
    record: AnyRunRecord,
    calls: Iterable[ToolExecution],
    nested_host: NestedToolHost | None,
    refused: Iterable[str] = (),
) -> None:
    extra, extra_refused = ((), ()) if nested_host is None else nested_host.drain_failures()
    count_tool_failures(record.failing_tools, chain(calls, extra))
    count_tool_refusals(record.failing_tools, chain(refused, extra_refused))


def _entity(record: AnyRunRecord) -> str | None:
    """Return the agent or team the run belongs to, which its loop's warnings name."""
    return record.agent_id if isinstance(record, RunRecord) else record.team_id


def _waits_for_decision(record: AnyRunRecord) -> bool:
    return any(requirement.needs_confirmation for requirement in record.requirements)


async def _answer_batch(
    messages: list[Message],
    results: Sequence[Message],
    hooks: Sequence[AfterToolBatchHook],
    *,
    ends_run: bool,
) -> bool:
    """Append one batch's results and return whether the batch stops the run, running ``hooks`` only when it does not.

    Each result is one canonical tool message; media leave them first, so a wire that merges results never carries
    them, and reach the model on one user message after the results. Every batch path answers here, so one rule
    decides the stop: a batch stops the run when ``ends_run`` says the loop ends it or any of its results does,
    counting the results a resumed batch answered before its pause. No later request reads what a hook would add after
    a batch that stops the run, so none runs. A hook that returns True stops the run after the batch it answered as
    it stands, its results' own outcomes and stop flags untouched, and no later hook runs.
    """
    follow_up = media_follow_up(results)
    messages.extend(results)
    if follow_up is not None:
        messages.append(follow_up)
    if ends_run or _batch_stops_run(messages):
        return True
    for hook in hooks:
        if await hook(messages, results) is True:
            return True
    return False


def _batch_stops_run(messages: Sequence[Message]) -> bool:
    """Return whether a result of the batch the live messages end with stops the run.

    The batch's results are the tool messages after its assistant message, whichever entry answered them.
    """
    for message in reversed(messages):
        if message.role == "assistant":
            return False
        if message.role == "tool" and message.stop_after_tool_call:
            return True
    return False


def _stamp_answering_model(record: AnyRunRecord, identity: ModelIdentity, model_name: str | None) -> None:
    """Stamp ``record`` with the answering identity and configured model reference."""
    record.model, record.model_provider = identity.id, identity.provider
    if model_name is not None:
        record.model_name = model_name


async def _stamp_request_identity(model: ModelProvider, request: ModelRequest, turn: TurnCompleted) -> None:
    """Fill missing stamps only when the dispatched request matches the static route."""
    meta = turn.message.meta
    if meta.attempt_rewritten:
        return
    static_routing = model.cache_route_key
    cache_routing = meta.cache_routing if meta.cache_routing is not None else static_routing
    request_identity = meta.request_identity
    if cache_routing != static_routing:
        # A wrapper may have stamped its projected request using the static route before seeing the answer.
        request_identity = None
    elif request_identity is None:
        # Digesting a long history would stall the replies sharing the event loop; the turn is still this stream's.
        request_identity = (await asyncio.to_thread(request_prefixes, model, request))[-1]
    if request_identity != meta.request_identity or cache_routing != meta.cache_routing:
        turn.message.meta = replace(meta, request_identity=request_identity, cache_routing=cache_routing)


class _StoppedBeforeOutput:
    """End the loop as completed without accepting an assistant message for this request."""


@dataclass(frozen=True, slots=True)
class _RetryEmptyOutput:
    """Make another logical request with a corrective notice instead of accepting the assistant message."""

    notice: Message


class _RetryWithoutOptionalInput:
    """Resend this logical request without the optional tail that did not fit."""


type _TurnResult = TurnCompleted | _StoppedBeforeOutput | _RetryEmptyOutput | _RetryWithoutOptionalInput
type _StreamItem = StreamEvent | _StoppedBeforeOutput | BaseException | None  # None is EOF.


async def _cancel_stream_tasks(*tasks: asyncio.Future[Any] | None) -> None:
    active = [task for task in tasks if task is not None]
    for task in active:
        task.cancel()
    await wait_for_future_until_complete(asyncio.gather(*active, return_exceptions=True))


async def _produce_request_events(
    open_stream: Callable[[], AsyncIterator[StreamEvent]],
    items: asyncio.Queue[_StreamItem],
    advance: asyncio.Event,
    stopping: asyncio.Event,
    interrupted: Callable[[], bool] | None,
) -> None:
    """Keep the provider's scopes on this task across pulls and through stream closure."""
    if interrupted is not None and interrupted():
        await items.put(_StoppedBeforeOutput())
        return
    terminal: BaseException | None = None
    try:
        stream = open_stream()
        async with closing_async_stream(stream):
            async for event in stream:
                await items.put(event)
                # Don't pull ahead of the consumer: arbitrate after each raw event before requesting the next.
                await advance.wait()
                advance.clear()
    except BaseException as error:
        terminal = error
    if not stopping.is_set():
        await items.put(terminal)


async def _request_events(  # noqa: C901, PLR0912
    stream: Callable[[], AsyncIterator[StreamEvent]],
    steer: StreamSteerHook,
    interrupted: Callable[[], bool] | None,
) -> AsyncIterator[StreamEvent | _StoppedBeforeOutput]:
    """Race raw events against Steer without moving a provider's stream between tasks."""
    items = asyncio.Queue[_StreamItem](maxsize=1)
    advance, stopping = asyncio.Event(), asyncio.Event()
    producer = asyncio.create_task(_produce_request_events(stream, items, advance, stopping, interrupted))
    waiter: asyncio.Future[object] | None = None
    pending: asyncio.Task[_StreamItem] | None = None
    try:
        waiter = asyncio.ensure_future(steer.wait())
        while True:
            item: _StreamItem = None
            if waiter is None:
                item = await items.get()
            else:
                if pending is None:
                    pending = asyncio.create_task(items.get())
                await asyncio.wait((pending, waiter), return_when=asyncio.FIRST_COMPLETED)
                if pending.done() or not items.empty():
                    # A queued event, EOF or exception takes precedence even if the get task has not run yet.
                    item = await pending
                    pending = None
            if pending is None:
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, _StoppedBeforeOutput):
                    break
                commit_barrier = commits_attempt(item) and not isinstance(item, SteerableCommit)
                if waiter is not None and (isinstance(item, TurnCompleted) or commit_barrier):
                    await _cancel_stream_tasks(waiter)
                    waiter = None
                yield item
                advance.set()
            if waiter is not None and waiter.done() and items.empty():
                waiter.result()
                if steer.confirm():
                    break
                waiter = asyncio.ensure_future(steer.wait())
    finally:
        stopping.set()
        # Even on Stop, wait for the producer to unwind all provider scopes on its own task before we exit.
        await _cancel_stream_tasks(producer, waiter, pending)
    yield _StoppedBeforeOutput()


async def _stream_turn(  # noqa: C901, PLR0912, PLR0915
    model: ModelProvider,
    request: ModelRequest,
    state: LoopState,
    tracker: StreamTracker,
    hooks: LoopHooks,
    *,
    steer: StreamSteerHook | None,
    retry_notice: Message | None,
    retrying_without_tail: bool,
) -> AsyncIterator[TextDelta | ReasoningDelta | ReasoningReset | _TurnResult]:
    """Stream one request, yielding its deltas and then its finished turn.

    The finished turn records the identity of ``request`` (``llm.request_identity``), unless a pipeline stage answered
    it with another request in its place (``meta.attempt_rewritten``) or recorded the identity as it sent the request.

    When the stream is cut off by cancellation, a provider error, or a consumer that stops reading, the active attempt's
    reported usage is kept under its billing identity and the run record updates its answering model whenever the active
    attempt emitted output or usage. A terminal provider error identifies its route even without output or usage.
    """
    record, budget, control = state.record, state.model_call_budget, hooks.turn_control

    def start_stream() -> AsyncIterator[StreamEvent]:
        if not retrying_without_tail:
            record.model_calls = budget._start_request() if budget is not None else (record.model_calls or 0) + 1
        if retry_notice is not None and request.optional_tail_id is None:
            state.staged_message_ids.remove(retry_notice.id)
        if control is not None and not retrying_without_tail:
            control.request_started()
        return model.stream(request)

    turn: TurnCompleted | None = None
    steered: _StoppedBeforeOutput | None = None
    handed_off = False
    stamped_model = False
    committed = False
    committed_work = False
    shown: list[str] = []
    try:
        interrupted = control.is_interrupted if control is not None else None
        events = start_stream() if steer is None else _request_events(start_stream, steer, interrupted)
        async with closing_async_stream(events):
            async for event in events:
                if isinstance(event, _StoppedBeforeOutput):
                    steered = event
                    break
                if request.optional_tail_id is not None:
                    committed = committed or commits_attempt(event)
                tracker.observe(event)
                if isinstance(event, UsageReported):
                    if (received := tracker.reported.received) is not None and received.reported:
                        _notify_in_flight_usage(hooks, state, tracker, received, event.in_flight_call)
                elif isinstance(event, TextDelta):
                    shown.append(event.text)
                    yield event
                elif isinstance(event, ReasoningDelta | ReasoningReset):
                    yield event
                elif isinstance(event, ModelSelected):
                    # A new route can follow reasoning that a refused attempt rolled back.
                    committed = False
                    committed_work = False
                elif isinstance(event, StreamProgress) and event.commits:
                    committed_work = True
                elif isinstance(event, TurnCompleted):
                    turn = event
        if steered is not None:
            assert steer is not None
            billing_messages: list[Message] = []
            recorded_usage = _keep_unaccepted(billing_messages, record, None, tracker, "")
            handed_off = True  # The request's usage has been settled, without appending an assistant message.
            if billing_messages:
                steer.record_aborted_usage(record, billing_messages)
            if recorded_usage:
                _notify_usage_updated(hooks, state)
            yield steered
            return
        try:
            turn = _validate_completed_turn(turn, provider=tracker.identity.provider)
        except ModelOutputLimitError:
            state.request_index += 1
            if (
                committed_work
                or not state.can_request
                or hooks.retry_empty_output is None
                or (notice := hooks.retry_empty_output(state.messages)) is None
            ):
                raise
            billing_messages = []
            _keep_unaccepted(billing_messages, record, turn, tracker, "")
            handed_off = True
            # Keep a per-request ledger entry without putting a billing-only assistant message into replay.
            carry_request_usage(record, billing_messages)
            _notify_usage_updated(hooks, state)
            yield _RetryEmptyOutput(notice)
            return
        await _stamp_request_identity(model, request, turn)
        if retry_notice is not None:
            state.staged_message_ids.discard(retry_notice.id)
        yield replace(turn, omitted_optional_tail=True) if retrying_without_tail else turn
        # The consumer asked for more, so it holds the turn and accepts it before its next suspension point.
        handed_off = True
    except ModelSafeguardRefusal as error:
        stamped_model = True
        _stamp_answering_model(
            record,
            replace(
                tracker.identity,
                id=error.model_id or tracker.identity.id,
                provider=error.provider or tracker.identity.provider,
            ),
            tracker.model_name,
        )
        if error.usage.reported and tracker.reported.received is None:
            tracker.reported.observe(UsageReported(error.usage))
        raise
    except (ContextWindowExceeded, RequiredInputUnavailableError) as error:
        # The fallback chain already rules out committed work for RequiredInputUnavailableError.
        if (
            request.optional_tail_id is None
            or (isinstance(error, ContextWindowExceeded) and committed)
            or (turn is not None and turn.message.tool_calls)
        ):
            if isinstance(error, ProviderError):
                _stamp_answering_model(record, tracker.identity, tracker.model_name)
                stamped_model = True
            raise
        # Keep usage from declined routes without changing the answering model or replay history.
        billing_messages = []
        recorded_usage = _keep_unaccepted(billing_messages, record, turn, tracker, "", stamp_model=False)
        handed_off = True
        carry_request_usage(record, billing_messages)
        if recorded_usage:
            _notify_usage_updated(hooks, state)
        yield _StoppedBeforeOutput() if request.requires_optional_tail else _RetryWithoutOptionalInput()
    except ProviderError:
        _stamp_answering_model(record, tracker.identity, tracker.model_name)
        stamped_model = True
        raise
    finally:
        if not handed_off and _keep_unaccepted(
            state.messages,
            record,
            turn,
            tracker,
            "".join(shown),
            stamp_model=not stamped_model,
        ):
            _notify_usage_updated(hooks, state)


def _keep_unaccepted(
    messages: list[Message],
    record: AnyRunRecord,
    turn: TurnCompleted | None,
    tracker: StreamTracker,
    shown: str,
    *,
    stamp_model: bool = True,
) -> bool:
    """Keep a cut-off request under its answering identity and return whether new usage or a turn was recorded."""
    metrics = record.metrics
    assert metrics is not None
    for prior_identity, prior_metrics in tracker.prior_usage:
        _count_request(metrics, prior_metrics, prior_identity)
    if turn is not None:
        sums_attempts = turn.message.meta.aggregate_usage
        answered = answering_identity(turn.message, tracker.identity)
        if stamp_model:
            _stamp_answering_model(record, answered, tracker.model_name)
        _keep_cut_off(messages, metrics, answered, turn.message.metrics, shown, sums_attempts=sums_attempts)
        return True
    active_billed = tracker.reported.received
    active_reported = active_billed is not None and active_billed.reported
    if stamp_model and (tracker.answered or active_reported):
        _stamp_answering_model(record, tracker.identity, tracker.model_name)
    _keep_cut_off(
        messages,
        metrics,
        tracker.identity,
        active_billed,
        shown,
        sums_attempts=tracker.reported.sums_attempts,
    )
    return bool(tracker.prior_usage or active_reported)


def _validate_completed_turn(turn: TurnCompleted | None, *, provider: str) -> TurnCompleted:
    """Return ``turn`` once validated, raising when the stream ended without a turn or with an abnormal stop."""
    if turn is None:
        raise incomplete_stream_error(provider=provider)
    stop = turn.stop_reason
    msg = turn.message
    has_text = bool(msg.get_content_string().strip())
    has_calls = bool(msg.tool_calls)
    if not has_calls and has_text:
        return turn
    if turn.context_window_exceeded:
        error_msg = "Model stopped with model_context_window_exceeded before completing the response"
        raise ContextWindowExceeded(error_msg, provider=provider, provider_code=turn.raw_stop_reason)
    detail = f" ({turn.raw_stop_reason})" if turn.raw_stop_reason else ""
    if stop == "tool_use" and not has_calls:
        error_msg = f"Model stopped with tool_use{detail} but returned no tool calls"
        raise ProviderError(error_msg, provider=provider, provider_code=turn.raw_stop_reason)
    phase = "completing tool calls" if has_calls else "producing output"
    if stop in {"content_filter", "refusal"}:
        raise ModelSafeguardRefusal(
            provider=provider,
            usage=msg.metrics,
            message=f"Model stopped with {stop}{detail} before {phase}",
            provider_code=turn.raw_stop_reason,
        )
    if stop == "incomplete":
        raise incomplete_turn_error(
            provider=provider,
            raw_stop_reason=turn.raw_stop_reason,
            phase=phase,
        )
    if stop == "output_limit" and not has_calls:
        has_reasoning = bool(msg.reasoning_content or msg.redacted_reasoning_content)
        while_reasoning = " while reasoning" if has_reasoning else ""
        lower_effort = ", lower reasoning effort," if has_reasoning else ""
        error_msg = (
            f"The model hit its output token limit{while_reasoning} before producing any text or tool calls. "
            f"Ask for the work in smaller steps{lower_effort} or raise the model's output token limit."
        )
        raise ModelOutputLimitError(error_msg)
    return turn


def _keep_cut_off(
    messages: list[Message],
    metrics: RunMetrics,
    identity: ModelIdentity,
    billed: MessageMetrics | None,
    shown: str,
    *,
    sums_attempts: bool,
) -> None:
    """Append the message that stands for a cut-off request, if it reported usage or streamed text.

    It holds the usage the request ``billed``, counted once in ``metrics``, and the text it had ``shown``.
    """
    if billed is not None and not billed.reported:
        billed = None
    if billed is None and not shown:
        return
    message = Message(
        role="assistant",
        meta=MessageMeta(
            model=ModelProvenance(identity.id, identity.provider),
            cut_off_text=shown or None,
            aggregate_usage=sums_attempts,
        ),
    )
    messages.append(message)
    if billed is not None:
        message.metrics = billed
        _count_request(metrics, billed, identity)


def _count_request(metrics: RunMetrics, usage: MessageMetrics, identity: ModelIdentity) -> None:
    metrics.add(usage, model_id=identity.id, provider=identity.provider)
    if metrics.time_to_first_token is None:
        metrics.time_to_first_token = usage.time_to_first_token


def _record_batch(record: AnyRunRecord, batch: ToolBatch) -> None:
    """Add every call's execution to the record in call order, refused and paused ones included.

    Recording before dispatch reserves the whole native batch against the shared limit. A resume inherits those
    charges except for uncounted refusals and calls skipped when an earlier stage paused.
    """
    if record.tools is None:
        record.tools = []
    record.uncounted_tool_calls += sum(isinstance(call, RefusedCall) and not call.counts for call in batch.calls)
    record.tools.extend(call.execution for call in batch.calls)


__all__ = [
    "EMPTY_REQUEST",
    "NO_HOOKS",
    "AfterPartialDispatchHook",
    "AfterToolBatchHook",
    "AfterTurnHook",
    "AnswerToolCalls",
    "BeforeDispatchHook",
    "BeforeRequestHook",
    "ContinueAfterTextHook",
    "ContinueText",
    "EndRun",
    "LoopEndHook",
    "LoopEnded",
    "LoopEvent",
    "LoopHooks",
    "LoopState",
    "LoopStopReason",
    "ModelCallBudget",
    "OptionalInputHook",
    "PassText",
    "PlanToolBatchHook",
    "RequestDecision",
    "RetryEmptyOutput",
    "RewriteRequestHook",
    "RewriteToolCalls",
    "SendRequest",
    "StopText",
    "StreamSteerHook",
    "TextContinuation",
    "TurnLoopControl",
    "TurnProgressHook",
    "run_model_loop",
]
