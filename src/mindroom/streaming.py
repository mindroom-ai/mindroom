"""Streaming response state machine: placeholder, progressive edits, tool traces, cancellation."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal, NoReturn, Protocol

from mindroom import interactive
from mindroom.ai_run_metadata import streaming_ai_run_content
from mindroom.cancellation import (
    current_task_is_process_shutdown,
    request_task_cancel,
)
from mindroom.constants import runtime_matrix_homeserver
from mindroom.live_frames.frames import LIVE_CHECKPOINT_KEY, LiveDocs, recover_job_handle
from mindroom.live_frames.publisher import LivePublisher
from mindroom.live_frames.transport import homeserver_relays_live_frames
from mindroom.llm.events import ToolCompleted, ToolProgress, ToolStarted
from mindroom.llm.provider import ReasoningDelta, ReasoningReset, TextDelta
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import build_edit_event_content, edit_message_result
from mindroom.matrix.large_messages import should_send_oversized_nonterminal_streaming_edit
from mindroom.matrix.mentions import format_message_with_mentions, visible_markdown
from mindroom.matrix.message_builder import markdown_to_html
from mindroom.matrix.provenance import TurnOutput, stamped
from mindroom.matrix.room_membership import joined_mention_entity_names
from mindroom.matrix.utf16 import utf16_length
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    REASONING_CONTENT_KEY,
    RESOLVED_IN_TURN_KEY,
    SILENT_SCHEDULE_RUN_EVENT_TYPE,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
    STREAM_VISIBLE_BODY_KEY,
    STREAM_WARMUP_SUFFIX_KEY,
    is_no_reply_prefix,
    is_standalone_no_reply,
    without_no_report_lines,
)
from mindroom.orchestration.runtime import log_cancelled_response
from mindroom.reply_presentation import (
    INTERRUPTED_RESPONSE_NOTE,
    PROGRESS_PLACEHOLDER,
    STREAM_ERROR_RESPONSE_NOTE,
    Presentation,
    ProgressPermission,
    Segment,
    current_answer,
    project_answer,
    render_body,
    render_stream_body,
    with_answer,
)
from mindroom.run_metadata_keys import AI_RUN_METADATA_KEY
from mindroom.streaming_warmup import RenderedWarmupLine, WorkerWarmupState
from mindroom.timing import emit_timing_event
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import (
    CollectedStreamPresentation,
    FailedReply,
    StreamingLifecycleSuspensionError,
    StreamingPresentation,
    StructuredStreamChunk,
    project_reply_text,
    serialize_tool_trace_entry,
)
from mindroom.tool_system.events import tool_entry_live_started_at as _tool_entry_live_started_at
from mindroom.tool_system.events import tool_trace_identity as _tool_trace_identity
from mindroom.tool_system.events import tool_traces_match as _tool_traces_match
from mindroom.tool_system.runtime_context import worker_progress_pump_scope

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence

    import nio

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.history.reply_compactions import ReplyCompactions
    from mindroom.matrix.client_delivery import DeliveredMatrixEvent
    from mindroom.message_target import MessageTarget
    from mindroom.reply_ai_run_progress import ReplyAiRunProgress
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.tool_system.events import StreamInputChunk, ToolTraceEntry
    from mindroom.tool_system.runtime_context import WorkerProgressEvent, WorkerProgressPump

logger = get_logger(__name__)

__all__ = [
    "InitialSend",
    "PausePresentationError",
    "ProgressDelivered",
    "ProgressPublisher",
    "ProgressState",
    "ProgressStream",
    "ProgressWriteAhead",
    "StreamCompletion",
    "StreamingDeliveryError",
    "TerminalStreamAnswer",
    "send_streaming_response",
    "stream_progress_edits",
]

_INTERRUPTED_RESPONSE_NOTE = INTERRUPTED_RESPONSE_NOTE
_STREAM_ERROR_RESPONSE_NOTE = STREAM_ERROR_RESPONSE_NOTE


@dataclass(frozen=True, slots=True)
class TerminalStreamAnswer:
    """The selected terminal draft and its hook scope, before any hooks run."""

    text: str | None
    scope: Literal["whole", "streamed", "retained"] = "whole"

    def transforms_stream(self, can_retire_progress: Callable[[], bool]) -> bool:
        """Resolve hook scope, consulting the durable display only for a retained answer."""
        return self.scope == "streamed" or (self.scope == "retained" and not can_retire_progress())


@dataclass(frozen=True, slots=True)
class StreamCompletion:
    """A drained stream's answer and the progress that reached Matrix, before any terminal write."""

    span: Segment
    event_id: str | None = None
    terminal: TerminalStreamAnswer | None = None
    acknowledged_body: str | None = None
    acknowledged_visible_state: Literal["none", "placeholder_only", "visible_body"] = "none"
    reasoning_content: dict[str, Any] | None = None
    live_checkpoint: dict[str, Any] | None = None
    failed_reply: FailedReply | None = None
    record_live_presentation: Callable[[], Awaitable[None]] | None = None
    audit_tool_trace: tuple[ToolTraceEntry, ...] = ()

    def answer(self) -> TerminalStreamAnswer:
        """A stream without a separate terminal draft answers with its span."""
        return self.terminal or (
            TerminalStreamAnswer(self.span.text, "streamed") if self.span.text.strip() else TerminalStreamAnswer(None)
        )


# How long queued and in-flight progress edits get to land before stopping the stream cancels them.
_STREAM_DELIVERY_DRAIN_TIMEOUT_SECONDS = 5.0


class _NonTerminalDeliveryError(Exception):
    """Internal wrapper for non-terminal delivery failures."""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


class StreamingDeliveryError(Exception):
    """A stream that stopped on a failure, without writing an ending: the reply's span exit writes it from ``error``."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


class PausePresentationError(StreamingDeliveryError):
    """The stream paused for approval but could not show the paused presentation."""


def _raise_nonterminal_delivery_error(error: Exception) -> NoReturn:
    """Raise one wrapped non-terminal delivery error for unified rollback handling."""
    raise _NonTerminalDeliveryError(error) from error


def _complete_capture_completions(capture_completions: tuple[asyncio.Future[None], ...]) -> None:
    for capture_completion in capture_completions:
        if not capture_completion.done():
            capture_completion.set_result(None)


@dataclass(frozen=True)
class _CommittedDeliveryState:
    """The frozen stream state one delivery attempt carries; once that delivery lands, it is what reached Matrix."""

    span: Segment
    placeholder_progress_sent: bool
    rendered_body: str
    visible_body_state: Literal["placeholder_only", "visible_body"]
    tool_trace_version: int = 0
    ai_run_version: tuple[int, str | None, str | None, bool] | None = None


def _normalize_stream_accumulated_text(text: str) -> str:
    """Treat whitespace-only stream text as empty without trimming a nonblank draft."""
    return text if text.strip() else ""


def _copy_span(span: Segment) -> Segment:
    """Isolate a span's mutable trace and nested payloads without deep-copying the dataclasses."""
    if not span.tool_trace and span.team_state is None:
        return span
    memo: dict[int, Any] = {}
    trace: list[ToolTraceEntry] = []
    for entry in span.tool_trace:
        call = entry.call
        if call is not None:
            call = replace(call, tool_args=deepcopy(call.tool_args, memo))
        trace.append(replace(entry, call=call))
    return replace(span, tool_trace=tuple(trace), team_state=deepcopy(span.team_state, memo))


@dataclass(frozen=True, slots=True)
class _LiveStateKey:
    event_id: str
    allowed_entity_names: frozenset[str] | None
    accumulated_text: str
    reasoning_text: str
    segment_count: int
    activity_key: tuple[int, bool]
    compactions_key: tuple[ReplyCompactions | None, int]
    tools_key: tuple[bool, int, int, int]
    includes_answer: bool
    pending_mid_turn: tuple[dict[str, str], ...]


@dataclass(frozen=True, slots=True)
class _PreparedStreamingDelivery:
    """One frozen streaming progress delivery attempt."""

    content: dict[str, Any]
    display_text: str
    presentation: Presentation
    visible_trace: tuple[ToolTraceEntry, ...]
    committed_state: _CommittedDeliveryState
    had_warmup_suffix: bool
    # The stream's pending-character count when this delivery's state was captured.
    chars_since_last_update: int


@dataclass(frozen=True, slots=True)
class _StreamingDeliverySnapshot:
    """Immutable state needed to format one outbound streaming payload."""

    config: Config
    runtime_paths: RuntimePaths
    span: Segment
    presentation: Presentation
    body: str
    visible_trace: tuple[ToolTraceEntry, ...]
    event_id: str | None
    effective_thread_id: str | None
    reply_to_event_id: str | None
    latest_thread_event_id: str | None
    room_mode: bool
    extra_content: Mapping[str, Any] | None
    warmup_suffix_lines: tuple[RenderedWarmupLine, ...]
    stream_status: str
    markdown_renderer: Callable[[str], str]
    allowed_entity_names: frozenset[str] | None
    chars_since_last_update: int
    tool_trace_version: int = 0
    ai_run_version: tuple[int, str | None, str | None, bool] | None = None


def _progress_state(prepared: _PreparedStreamingDelivery) -> ProgressState:
    return ProgressState(
        presentation=prepared.presentation,
        placeholder_only=prepared.committed_state.visible_body_state == "placeholder_only",
    )


def _visible_text(
    accumulated_text: str,
    *,
    check_cutoff_mention: bool,
) -> str:
    """Return the text a reply shows for its accumulated text.

    Progress edits and live frames both show this text, so they never disagree about what is visible.
    """
    text_to_send = accumulated_text if accumulated_text.strip() else PROGRESS_PLACEHOLDER
    response = interactive.parse_and_format_interactive(text_to_send, extract_mapping=True, warn_unparsed=False)
    display_text = response.formatted_text
    # A cut-off mention can be another valid user ID, so it waits.
    last_word = display_text.rsplit(maxsplit=1)[-1] if display_text[-1:].strip() else ""
    if check_cutoff_mention and "@" in last_word:
        display_text = display_text.removesuffix(last_word).rstrip()
    return interactive.hide_unfinished_interactive(display_text) or PROGRESS_PLACEHOLDER


def _prepare_delivery_from_snapshot(snapshot: _StreamingDeliverySnapshot) -> _PreparedStreamingDelivery:
    """Format one outbound payload from immutable stream state."""
    # Rendering segments trims text; only a word at the raw span's open end might be cut off.
    check_cutoff_mention = bool(snapshot.span.text[-1:].strip())
    display_text = _visible_text(snapshot.body, check_cutoff_mention=check_cutoff_mention)
    presentation = snapshot.presentation
    if snapshot.body.strip() and display_text != snapshot.body:
        answer = current_answer(presentation, snapshot.span.span_id)
        if answer is not None and answer.span_id == snapshot.span.span_id:
            # Checkpoint only the shown part of this answer; earlier work and restart notes stay typed.
            shown = _visible_text(answer.text, check_cutoff_mention=check_cutoff_mention)
            projected = project_answer(replace(answer, text="" if shown == PROGRESS_PLACEHOLDER else shown))
            base = replace(presentation, segments=presentation.segments[:-1])
            # Keep a standalone placeholder checkpoint, but not an empty answer after a restart note.
            presentation = with_answer(base, projected) if base.segments else replace(base, segments=(projected,))

    latest_for_message = (
        snapshot.latest_thread_event_id if snapshot.event_id is None and not snapshot.room_mode else None
    )
    extra_content = dict(snapshot.extra_content or {})
    extra_content[STREAM_STATUS_KEY] = snapshot.stream_status
    content = format_message_with_mentions(
        config=snapshot.config,
        runtime_paths=snapshot.runtime_paths,
        text=display_text,
        thread_event_id=snapshot.effective_thread_id if snapshot.event_id is None else None,
        reply_to_event_id=snapshot.reply_to_event_id if snapshot.event_id is None else None,
        latest_thread_event_id=latest_for_message,
        tool_trace=list(snapshot.visible_trace) or None,
        extra_content=extra_content,
        markdown_renderer=snapshot.markdown_renderer,
        allowed_entity_names=snapshot.allowed_entity_names,
    )
    # Matrix suppresses progress notices before evaluating mention push rules.
    content["msgtype"] = "m.notice"
    canonical_visible_body = content["body"]
    if snapshot.warmup_suffix_lines:
        content[STREAM_VISIBLE_BODY_KEY] = canonical_visible_body
        warmup_suffix = "\n".join(line.text for line in snapshot.warmup_suffix_lines)
        content[STREAM_WARMUP_SUFFIX_KEY] = warmup_suffix
        display_text = f"{display_text}\n\n{warmup_suffix}" if display_text else warmup_suffix
        content["body"] = f"{content['body']}\n\n{warmup_suffix}"
        suffix_html = "".join(f"<p>{line.html}</p>" for line in snapshot.warmup_suffix_lines)
        content["formatted_body"] = f"{content['formatted_body']}{suffix_html}"

    return _PreparedStreamingDelivery(
        content=content,
        display_text=display_text,
        presentation=presentation,
        visible_trace=snapshot.visible_trace,
        committed_state=_CommittedDeliveryState(
            span=snapshot.span,
            placeholder_progress_sent=not snapshot.body.strip(),
            rendered_body=canonical_visible_body,
            visible_body_state=(
                "placeholder_only" if canonical_visible_body == PROGRESS_PLACEHOLDER else "visible_body"
            ),
            tool_trace_version=snapshot.tool_trace_version,
            ai_run_version=snapshot.ai_run_version,
        ),
        had_warmup_suffix=bool(snapshot.warmup_suffix_lines),
        chars_since_last_update=snapshot.chars_since_last_update,
    )


@dataclass(frozen=True, slots=True)
class ProgressState:
    """What a streaming progress write can show."""

    presentation: Presentation
    placeholder_only: bool


class ProgressWriteAhead(Protocol):
    """Records one direct progress edit before it is sent, or with ``shown_live``, what live frames already showed."""

    def __call__(self, progress: ProgressState, *, shown_live: bool = False) -> Awaitable[ProgressPermission]:
        """Return whether to send the edit."""
        ...


# Reports the progress edit that landed on the reply's event.
type ProgressDelivered = Callable[[ProgressState, str], None]


class InitialSend(Protocol):
    """Write the stream's first visible event through the reply's records."""

    def __call__(
        self,
        client: nio.AsyncClient,
        room_id: str,
        content: dict[str, Any],
        display_text: str,
        /,
        *,
        progress: ProgressState,
    ) -> Awaitable[DeliveredMatrixEvent | None]:
        """Return the event created for this stream, if delivery succeeds."""
        ...


# One complete presentation of a response whose terminal delivery has another owner.
type ProgressPublisher = Callable[[StructuredStreamChunk], Awaitable[None]]


@dataclass
class ProgressStream:
    """Publish span progress and retain its final live watermark after the stream closes."""

    _publish: ProgressPublisher
    live_checkpoint: dict[str, Any] | None = None

    async def __call__(self, chunk: StructuredStreamChunk) -> None:
        """Publish the span's latest progress."""
        await self._publish(chunk)


@dataclass
class _StreamingResponse:
    """Manages a streaming response with incremental message updates."""

    target: MessageTarget
    config: Config
    runtime_paths: RuntimePaths
    room_id: str = field(init=False)
    reply_to_event_id: str | None = field(init=False)
    thread_id: str | None = field(init=False)
    room_mode: bool = field(init=False)
    event_id: str | None = None  # None until first message sent
    last_update: float = 0.0
    update_interval: float = 5.0
    min_update_interval: float = 0.5
    interval_ramp_seconds: float = 15.0
    update_char_threshold: int = 240
    min_update_char_threshold: int = 48
    min_char_update_interval: float = 0.35
    progress_update_interval: float = 1.0
    max_idle: float = 2.0
    latest_thread_event_id: str | None = None  # For MSC3440 compliance
    show_tool_calls: bool = True  # When False, omit inline tool call text and tool-trace metadata
    # Teams yield whole snapshots rather than deltas that continue the body.
    replaces_text: bool = field(default=False, kw_only=True)
    hold_no_reply: bool = False
    quiet_progress: Mapping[str, Any] | None = None
    withhold_draft: Callable[[], bool] | None = None
    _presentation: CollectedStreamPresentation = field(init=False, repr=False)
    provenance: TurnOutput = field(kw_only=True)
    extra_content: Mapping[str, Any] | None = None
    stream_started_at: float | None = None
    chars_since_last_update: int = 0
    last_delta_at: float | None = None
    last_boundary_refresh_at: float | None = None
    placeholder_progress_sent: bool = False
    pipeline_timing: DispatchPipelineTiming | None = None
    visible_event_id_callback: Callable[[str], None] | None = None
    visible_progress_callback: Callable[[str, Sequence[ToolTraceEntry]], None] | None = None
    pending_mid_turn_callback: Callable[[], tuple[dict[str, str], ...]] | None = None
    # The stream writes its reply through the reply's records. Each direct
    # progress edit is recorded before it is sent: ``progress_write_ahead``
    # defers an edit the records hold back, and refuses one they reject, which
    # fails the stream like a refused edit; ``progress_delivered`` reports the
    # edit that landed.
    progress_write_ahead: ProgressWriteAhead = field(kw_only=True)
    progress_delivered: ProgressDelivered = field(kw_only=True)
    # A progress-only stream edits an existing event, so it cannot create one.
    initial_send: InitialSend | None = None
    # Whether direct transport still speaks for a membership the bot is in.
    # Progressive edits are not a turn's answer, so they never reach the
    # outbox and nothing else would stop them writing into a conversation the
    # fence has already invalidated. The terminal delivery is exempt: it goes
    # through the outbox, which knows the difference between refusing an
    # answer and stranding one the homeserver may already hold.
    transport_is_current: Callable[[], Awaitable[bool]] | None = None
    base_presentation: Presentation = field(default_factory=Presentation)
    span_id: str | None = None
    # The reply's automatic compactions, which every write and frame shows.
    compactions: ReplyCompactions | None = None
    # Reads the active model payload for provisional streaming metadata until settled run metadata arrives.
    active_model: Callable[[], Mapping[str, str] | None] | None = None
    # Live provisional, status-less io.mindroom.ai_run progress for this reply span.
    ai_run_progress: ReplyAiRunProgress | None = None
    # Returns whether the current turn resolved its target thread, so creates/edits never auto-reopen it.
    resolved_in_turn: Callable[[], bool] | None = None
    _warmup_state: WorkerWarmupState = field(default_factory=WorkerWarmupState, init=False, repr=False)
    # Reuse only the last Markdown render; mentions and delivery metadata stay fresh.
    _render_markdown: Callable[[str], str] = field(
        default_factory=lambda: lru_cache(maxsize=1)(markdown_to_html),
        init=False,
        repr=False,
    )
    _acknowledged_progress: _CommittedDeliveryState | None = field(default=None, init=False, repr=False)
    _matched_presentation_state: tuple[Mapping[str, object] | None, Mapping[str, object] | None] | None = field(
        default=None,
        init=False,
        repr=False,
    )
    # The last live frame the last landed progress edit covers.
    _committed_live_seq: int = field(default=-1, init=False, repr=False)
    _inflight_nonterminal_capture: asyncio.Future[None] | None = field(default=None, init=False, repr=False)
    _inflight_nonterminal_capture_state: _CommittedDeliveryState | None = field(default=None, init=False, repr=False)
    # The model's reasoning this stream showed, which the terminal update keeps, and how long it was observed.
    reasoning_text: str = field(default="", init=False)
    _reasoning_segment_started_at: float | None = field(default=None, init=False, repr=False)
    _reasoning_segment_prev_len: int | None = field(default=None, init=False, repr=False)
    _reasoning_seconds: float = field(default=0.0, init=False, repr=False)
    # Each segment's UTF-16 start in the reasoning, the visible tool calls before it, and, once closed, its duration.
    _reasoning_segments: list[dict[str, int]] = field(default_factory=list, init=False, repr=False)
    _live_tool_cache: list[tuple[tuple[object, ...], dict[str, object]]] = field(
        default_factory=list,
        init=False,
        repr=False,
    )
    _live_state_cache: tuple[_LiveStateKey, LiveDocs] | None = field(default=None, init=False, repr=False)
    # This reply's live frames, once the homeserver relays them; durable edits are then checkpoints.
    live: LivePublisher | None = field(default=None, init=False, repr=False)
    # Frames start once the reply's event shows this stream: its adopted placeholder or its first progress write.
    _shows_stream: bool = field(default=False, init=False, repr=False)
    _transport_ended: bool = field(default=False, init=False, repr=False)
    # Set when the stream yields a handled FailedReply, so final ai_run reports status="error" and error details.
    _failed_reply: FailedReply | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Derive Matrix delivery fields from the canonical target."""
        self._presentation = CollectedStreamPresentation(
            show_tool_calls=self.show_tool_calls,
            track_hidden_tools=self.quiet_progress is not None,
            replaces_text=self.replaces_text,
            preview_limits=self.config.defaults.tool_trace_preview.to_limits(),
            live=True,
        )
        self.room_id = self.target.room_id
        self.thread_id = self.target.resolved_thread_id
        self.reply_to_event_id = self.target.reply_to_event_id
        self.room_mode = self.target.is_room_mode
        if self.base_presentation.segments:
            self._acknowledged_progress = _CommittedDeliveryState(
                span=Segment(kind="answer", text="", span_id=self.span_id),
                placeholder_progress_sent=False,
                rendered_body=render_body(self.base_presentation)[0],
                visible_body_state="visible_body",
            )

    @property
    def accumulated_text(self) -> str:
        """The span-local streaming text."""
        return self._presentation.response_text

    @accumulated_text.setter
    def accumulated_text(self, text: str) -> None:
        self._presentation.response_text = text

    @property
    def tool_trace(self) -> list[ToolTraceEntry]:
        """The span-local trace that can appear in progress."""
        return [] if self.quiet_progress is not None and not self.show_tool_calls else self._presentation.tool_trace

    @tool_trace.setter
    def tool_trace(self, trace: list[ToolTraceEntry]) -> None:
        if self.quiet_progress is None or self.show_tool_calls:
            self._presentation.tool_trace = trace

    @property
    def presentation_state(self) -> dict[str, object] | None:
        """The structured state of the span's team document."""
        return self._presentation.document_state

    @presentation_state.setter
    def presentation_state(self, state: dict[str, object] | None) -> None:
        self._presentation.document_state = state

    @property
    def tool_progress(self) -> dict[str, str]:
        """The latest output by running call ID, for live frames only."""
        return self._presentation.tool_progress

    @property
    def _tool_trace_version(self) -> int:
        return (
            0 if self.quiet_progress is not None and not self.show_tool_calls else self._presentation.tool_trace_version
        )

    @property
    def _tool_progress_version(self) -> int:
        return self._presentation.tool_progress_version

    def apply_chunk(self, chunk: StreamInputChunk) -> tuple[int, ...] | None:
        """Reduce an answer chunk and sample the delivery clock once for every text mutation."""
        self._presentation.show_tool_calls = self.show_tool_calls
        if isinstance(chunk, FailedReply):
            if self.hold_no_reply and not self.replaces_text:
                # The diagnostic ends the stream, but it is not a continuation of held model text.
                self.accumulated_text = self._visible_span(self._span_answer()).text
                if not self.accumulated_text:
                    chunk = replace(chunk, text=chunk.text.lstrip("\r\n"))
            self._failed_reply = chunk
        weights = self._presentation.apply_chunk(chunk)
        for weight in weights or ():
            self._count_text_mutation(weight)
        return weights

    def _span_answer(self) -> Segment:
        return Segment(
            kind="answer",
            text=_normalize_stream_accumulated_text(self.accumulated_text),
            span_id=self.span_id,
            tool_trace=tuple(self.tool_trace),
            team_state=self.presentation_state,
        )

    def _visible_span(self, span: Segment) -> Segment:
        if self.quiet_progress is not None:
            text = span.text
            previous_lines, _, last_line = text.rpartition("\n")
            # Hold a token-shaped trailing fragment, but not ordinary narration such as "No".
            if "_" in last_line and is_no_reply_prefix(last_line):
                text = previous_lines
            span = replace(span, text=without_no_report_lines(text))
        # Team snapshots already hold prefixes in each member's and the leader's text.
        return project_answer(
            span,
            hold_no_reply=("marker" if self.quiet_progress is not None else "prefix")
            if (self.hold_no_reply or self.quiet_progress is not None)
            and not self.replaces_text
            and self._failed_reply is None
            else None,
        )

    def _terminal_answer(self, span: Segment) -> TerminalStreamAnswer | None:
        """Use the projection before formatting: an unfinished interactive block still streams its transform."""
        candidate = self._presentation.final_candidate
        has_base = bool(self.base_presentation.segments)
        visible_check = self.hold_no_reply and self._failed_reply is None
        hold_prefix = visible_check and not self.replaces_text
        _, kind = project_reply_text(span.text, span.tool_trace, hold_no_reply="prefix" if hold_prefix else None)
        if isinstance(candidate, StructuredStreamChunk):
            if self._failed_reply is None:
                # A settled team document owns the candidate; the live document decides the hook scope.
                scope = "streamed" if kind == "answer" and not is_standalone_no_reply(candidate.content) else "whole"
                return TerminalStreamAnswer(candidate.content, scope)
            candidate = candidate.content
        if hold_prefix and candidate is not None:
            candidate = _normalize_stream_accumulated_text(candidate)
        text = span.text or candidate
        if has_base and visible_check and kind == "progress" and not candidate:
            # On replay, the durable display distinguishes earlier findings from tools and restart notes.
            return TerminalStreamAnswer(text, "retained")
        if not hold_prefix:
            if has_base:
                return TerminalStreamAnswer(text, "streamed")
            return TerminalStreamAnswer(candidate) if not span.text and candidate is not None else None
        if kind == "answer":
            return None  # The unheld span already owns the terminal answer.
        return TerminalStreamAnswer(text if kind == "held" else candidate or text)

    def _visible_trace(self, presentation: Presentation) -> tuple[ToolTraceEntry, ...]:
        if not self.show_tool_calls:
            return ()
        return tuple(entry for segment in presentation.segments for entry in segment.tool_trace)

    def _body_and_trace(self, presentation: Presentation, span: Segment) -> tuple[str, tuple[ToolTraceEntry, ...]]:
        body, trace = render_stream_body(presentation, span, has_base=bool(self.base_presentation.segments))
        return body, trace if self.show_tool_calls else ()

    def add_reasoning(self, text: str, *, started_at: float | None = None) -> None:
        """Append model reasoning, starting a new segment after other output at ``started_at``, or now when unknown."""
        if not text:
            return
        if self._reasoning_segment_started_at is None:
            self._reasoning_segment_started_at = time.monotonic() if started_at is None else started_at
            self._reasoning_segment_prev_len = len(self.reasoning_text)
            if self.reasoning_text and not self.reasoning_text.endswith("\n"):
                self.reasoning_text += "\n\n"
            self._reasoning_segments.append(
                {
                    "start": utf16_length(self.reasoning_text),
                    "after_tool": self.visible_tool_count(),
                },
            )
        self.reasoning_text += text

    def end_reasoning_segment(self) -> None:
        """Close the current reasoning segment, if any, adding its observed time."""
        if self._reasoning_segment_started_at is not None:
            elapsed = time.monotonic() - self._reasoning_segment_started_at
            self._reasoning_seconds += elapsed
            self._reasoning_segments[-1]["duration_ms"] = round(elapsed * 1000)
            self._reasoning_segment_started_at = None
            self._reasoning_segment_prev_len = None

    def discard_open_reasoning_segment(self) -> None:
        """Roll back only the current attempt's unfinished reasoning, including its separator."""
        if self._reasoning_segment_prev_len is not None:
            self._reasoning_segments.pop()
            self.reasoning_text = self.reasoning_text[: self._reasoning_segment_prev_len]
            self._reasoning_segment_started_at = None
            self._reasoning_segment_prev_len = None

    def visible_tool_trace(self) -> tuple[ToolTraceEntry, ...]:
        """Return the visible tool trace in reply order, including work from earlier spans."""
        return self._visible_trace(with_answer(self.base_presentation, self._span_answer()))

    def visible_tool_count(self) -> int:
        """Return how many tool calls the reply shows so far, where a new reasoning segment or compaction anchors."""
        return len(self.visible_tool_trace())

    def has_progress(self) -> bool:
        """Return whether the reply produced any text or tool call yet, a resumed attempt's included."""
        return bool(self.base_presentation.segments) or self._presentation.has_progress()

    @property
    def draft_progress_blocked(self) -> bool:
        """A liveness-independent privacy gate; the model and final delivery keep running."""
        return self.withhold_draft is not None and self.withhold_draft()

    @property
    def live_active(self) -> bool:
        """Whether live frames currently carry this reply's progress, making durable edits checkpoints."""
        return (
            self.live is not None
            and self.live.running
            and self._shows_stream
            and not self._transport_ended
            and not self.draft_progress_blocked
            and self.event_id is not None
        )

    def _sync_live_tools(self, trace: tuple[ToolTraceEntry, ...]) -> tuple[dict[str, object], ...]:
        cache, progress_map = self._live_tool_cache, self.tool_progress
        del cache[len(trace) :]
        for index, entry in enumerate(trace):
            running = entry.type == "tool_call_started"
            progress = progress_map.get(entry.tool_call_id) if running and entry.tool_call_id is not None else None
            started_at = _tool_entry_live_started_at(entry)
            render_key = (_tool_trace_identity(entry), started_at)
            key = (render_key, progress)
            cached = cache[index] if index < len(cache) else None
            if cached is not None and cached[0][0] == render_key:
                if cached[0] == key:
                    continue
                # Reuse serialized previews on progress changes, but reinsert both live fields in wire order.
                event = cached[1].copy()
                event.pop("progress", None)
                event.pop("started_at", None)
            else:
                event = serialize_tool_trace_entry(entry)
                # A missing public preview is not eligible for recovery from the full call.
                if not running and entry.truncated and entry.call is not None and "result_preview" in event:
                    handle = recover_job_handle(entry.result_preview, entry.call.result)
                    if handle is not None:
                        event["result_preview"] = handle
            if progress is not None:
                event["progress"] = progress
            if started_at is not None:
                event["started_at"] = started_at
            if index < len(cache):
                cache[index] = (key, event)
            else:
                cache.append((key, event))
        return tuple(event for _, event in cache)

    def live_state(self) -> tuple[str, LiveDocs] | None:
        """Return the reply's event id and what a live frame shows now, or None while frames must wait."""
        if not self.live_active:
            return None
        assert self.event_id is not None
        # Fenced interactive JSON can decode an escaped @, and resumed spans can already contain mentions.
        allowed_entity_names = (
            self._joined_mention_names()
            if self.base_presentation.segments or "@" in self.accumulated_text or "```" in self.accumulated_text
            else frozenset()
        )
        key = _LiveStateKey(
            event_id=self.event_id,
            allowed_entity_names=allowed_entity_names,
            accumulated_text=self.accumulated_text,
            reasoning_text=self.reasoning_text,
            segment_count=len(self._reasoning_segments),
            activity_key=(self._warmup_state.version, self.show_tool_calls),
            compactions_key=(self.compactions, self.compactions.version if self.compactions is not None else 0),
            tools_key=(
                self.show_tool_calls,
                self._tool_trace_version,
                self._tool_progress_version,
                len(self.tool_trace),
            ),
            includes_answer=(
                bool(self.accumulated_text and not self.accumulated_text.isspace())
                or bool(self.tool_trace)
                or self.presentation_state is not None
            ),
            pending_mid_turn=self.pending_mid_turn_callback() if self.pending_mid_turn_callback is not None else (),
        )
        cached = self._live_state_cache
        if cached is not None and cached[0] == key:
            return self.event_id, cached[1]
        reuse_body = (
            cached is not None
            and cached[0].accumulated_text == key.accumulated_text
            and cached[0].allowed_entity_names == key.allowed_entity_names
            and cached[0].includes_answer == key.includes_answer
            and (not self.base_presentation.segments or cached[0].tools_key[-1] == key.tools_key[-1])
        )
        reuse_tools = (
            cached is not None
            and cached[0].tools_key == key.tools_key
            and cached[0].includes_answer == key.includes_answer
        )
        if reuse_body and reuse_tools and cached is not None:
            md, tools = cached[1].md, cached[1].tools
        else:
            span = self._visible_span(self._span_answer())
            body, trace = self._body_and_trace(with_answer(self.base_presentation, span), span)
            if reuse_body and cached is not None:
                md = cached[1].md
            else:
                display_text = _visible_text(
                    body,
                    check_cutoff_mention=bool(span.text[-1:].strip()),
                )
                md = (
                    ""
                    if display_text == PROGRESS_PLACEHOLDER
                    else visible_markdown(
                        self.config,
                        self.runtime_paths,
                        display_text,
                        allowed_entity_names=key.allowed_entity_names,
                    )
                )
            tools = cached[1].tools if reuse_tools and cached is not None else self._sync_live_tools(trace)
        docs = LiveDocs(
            md=md,
            reasoning=self.reasoning_text,
            tools=tools,
            status=self._resolve_stream_status(),
            activity=(
                cached[1].activity
                if cached is not None and cached[0].activity_key == key.activity_key
                else "\n".join(
                    line.text for line in self._warmup_state.render_lines(show_tool_calls=self.show_tool_calls)
                )
            ),
            segments=(
                cached[1].segments
                if cached is not None and cached[0].segment_count == key.segment_count
                else tuple({"start": seg["start"], "after_tool": seg["after_tool"]} for seg in self._reasoning_segments)
            ),
            compactions=(
                cached[1].compactions
                if cached is not None and cached[0].compactions_key == key.compactions_key
                else (tuple(self.compactions.content() or ()) if self.compactions is not None else ())
            ),
            pending_mid_turn=key.pending_mid_turn,
        )
        self._live_state_cache = (key, docs)
        return self.event_id, docs

    def _append_incremental_text(self, new_chunk: str) -> None:
        """Append additive streaming text regardless of snapshot replacement mode."""
        weight = self._presentation.append_text(new_chunk)
        if weight is not None:
            self._count_text_mutation(weight)

    def _count_text_mutation(self, weight: int) -> None:
        self.chars_since_last_update += weight
        self.last_delta_at = time.time()

    def _current_update_interval(self, current_time: float) -> float:
        """Return the current throttling interval.

        Streaming starts with faster edits, then ramps toward the steady-state
        interval to reduce edit noise for long responses.
        """
        if self.stream_started_at is None or self.interval_ramp_seconds <= 0:
            return self.update_interval

        fast_interval = min(self.min_update_interval, self.update_interval)
        elapsed = max(0.0, current_time - self.stream_started_at)
        if elapsed >= self.interval_ramp_seconds:
            return self.update_interval

        progress = elapsed / self.interval_ramp_seconds
        return fast_interval + (self.update_interval - fast_interval) * progress

    def _current_char_threshold(self, current_time: float) -> int:
        """Return the current character threshold for triggering updates."""
        steady_threshold = max(1, self.update_char_threshold)
        if self.stream_started_at is None or self.interval_ramp_seconds <= 0:
            return steady_threshold

        fast_threshold = max(1, min(self.min_update_char_threshold, self.update_char_threshold))
        elapsed = max(0.0, current_time - self.stream_started_at)
        if elapsed >= self.interval_ramp_seconds:
            return steady_threshold

        progress = elapsed / self.interval_ramp_seconds
        threshold = fast_threshold + (self.update_char_threshold - fast_threshold) * progress
        return max(1, round(threshold))

    def _mark_nonterminal_delivery(
        self,
        prepared_delivery: _PreparedStreamingDelivery,
        *,
        boundary_refresh: bool = False,
    ) -> None:
        """Advance throttle state after one non-terminal send or edit reached Matrix."""
        now = time.time()
        if self.stream_started_at is None:
            self.stream_started_at = now
        self.last_update = now
        if self._live_state_matches(prepared_delivery.committed_state):
            self.last_delta_at = now
            self.last_boundary_refresh_at = now if boundary_refresh else None
            self.chars_since_last_update = 0
            return

        # The outbound payload was captured before newer live state arrived.
        # What the stream received after the capture stays pending, and
        # boundary-refresh eligibility stays intact, so a later request
        # delivers it when the throttle allows. The single delivery owner
        # captures and lands each edit, so the counter only grows in between.
        # A tool-trace or presentation change alone adds nothing here, just as
        # it adds nothing when it arrives between edits.
        self.last_boundary_refresh_at = None
        self.chars_since_last_update -= prepared_delivery.chars_since_last_update

    def _live_state_matches(self, captured: _CommittedDeliveryState) -> bool:
        """Return whether the live text, tool trace, and presentation still equal one captured state."""
        return (
            _normalize_stream_accumulated_text(self.accumulated_text) == captured.span.text
            and _tool_traces_match(self.tool_trace, captured.span.tool_trace)
            and self.presentation_state == captured.span.team_state
        )

    def matching_inflight_nonterminal_capture(self) -> asyncio.Future[None] | None:
        """Return the current in-flight capture when it already froze the live state."""
        if self._inflight_nonterminal_capture is None or self._inflight_nonterminal_capture_state is None:
            return None
        if self._live_state_matches(self._inflight_nonterminal_capture_state):
            return self._inflight_nonterminal_capture
        return None

    async def _throttled_send(
        self,
        client: nio.AsyncClient,
        *,
        progress_hint: bool = False,
        prior_delta_at: float | None = None,
        capture_completions: tuple[asyncio.Future[None], ...] = (),
    ) -> None:
        """Send/edit when either time or character thresholds are met."""
        current_time = time.time()
        if self.stream_started_at is None:
            self.stream_started_at = current_time
        current_interval = self._current_update_interval(current_time)
        if progress_hint:
            current_interval = min(current_interval, self.progress_update_interval)

        elapsed_since_last_update = current_time - self.last_update
        if self.live_active:
            # Frames carry progress; a durable edit is a checkpoint at the steady interval.
            if elapsed_since_last_update >= self.update_interval:
                await self._send_or_edit_message(
                    client,
                    # A finished warm-up line is cleared even before any text arrived; uncommitted ai_run rides checkpoints too.
                    allow_empty_progress=self._warmup_state.needs_warmup_clear_edit or self.has_uncommitted_ai_run(),
                    capture_completions=capture_completions,
                )
            else:
                _complete_capture_completions(capture_completions)
            return
        time_triggered = elapsed_since_last_update >= current_interval
        char_triggered = (
            self.chars_since_last_update >= self._current_char_threshold(current_time)
            and elapsed_since_last_update >= self.min_char_update_interval
        )
        idle_reference_delta_at = prior_delta_at if prior_delta_at is not None else self.last_delta_at
        idle_triggered = (
            self.chars_since_last_update > 0
            and idle_reference_delta_at is not None
            and (current_time - idle_reference_delta_at) >= self.max_idle
            and elapsed_since_last_update >= self.min_char_update_interval
        )
        should_send = time_triggered or char_triggered or idle_triggered
        allow_empty_progress = (progress_hint or self.has_uncommitted_ai_run()) and not self.accumulated_text.strip()
        if should_send and (self.accumulated_text.strip() or allow_empty_progress):
            await self._send_or_edit_message(
                client,
                allow_empty_progress=allow_empty_progress,
                capture_completions=capture_completions,
            )

    async def _send_or_edit_message(
        self,
        client: nio.AsyncClient,
        *,
        allow_empty_progress: bool = False,
        boundary_refresh: bool = False,
        force_nonterminal_delivery: bool = False,
        capture_completions: tuple[asyncio.Future[None], ...] = (),
    ) -> bool:
        """Send one progress update: the stream's first message, or an edit of it."""
        if self.draft_progress_blocked:
            _complete_capture_completions(capture_completions)
            return True
        prepared_delivery = await self._prepare_delivery_async(
            client=client,
            allow_empty_progress=allow_empty_progress,
        )
        if prepared_delivery is None:
            _complete_capture_completions(capture_completions)
            return True

        return await self._send_prepared_delivery(
            client,
            prepared_delivery=prepared_delivery,
            boundary_refresh=boundary_refresh,
            force_nonterminal_delivery=force_nonterminal_delivery,
            capture_completions=capture_completions,
        )

    async def _send_prepared_delivery(
        self,
        client: nio.AsyncClient,
        *,
        prepared_delivery: _PreparedStreamingDelivery,
        boundary_refresh: bool = False,
        force_nonterminal_delivery: bool = False,
        capture_completions: tuple[asyncio.Future[None], ...] = (),
    ) -> bool:
        """Send one prepared progress payload and return whether it landed.

        A failed initial send raises, failing the stream. A failed progress edit of an existing event returns ``False``
        and commits nothing, so the next edit resends the whole reply.
        """
        is_initial_send = self.event_id is None
        if (
            not is_initial_send
            and not force_nonterminal_delivery
            and not self._should_send_prepared_nonterminal_edit(prepared_delivery)
        ):
            if self.live_active:
                # Frames still carry progress, and the next scheduled checkpoint retries what is owed.
                self.last_update = time.time()
            _complete_capture_completions(capture_completions)
            return True
        if not await self._direct_transport_allowed() or self.draft_progress_blocked:
            # Nothing owed and nothing failed. An ended membership or a newly enabled draft hook blocks
            # this progress edit, not the final delivery that goes through its own checks in the outbox.
            _complete_capture_completions(capture_completions)
            return True
        if not is_initial_send and not await self._progress_permitted(prepared_delivery, capture_completions):
            return True
        capture = asyncio.get_running_loop().create_future()
        self._inflight_nonterminal_capture = capture
        self._inflight_nonterminal_capture_state = prepared_delivery.committed_state
        capture.set_result(None)
        _complete_capture_completions(capture_completions)
        progress = _progress_state(prepared_delivery)
        try:
            send = self._send_initial_content if is_initial_send else self._edit_existing_content
            send_succeeded = await send(
                client,
                content=prepared_delivery.content,
                display_text=prepared_delivery.display_text,
                progress=progress,
            )
        finally:
            if self._inflight_nonterminal_capture is capture:
                self._inflight_nonterminal_capture = None
                self._inflight_nonterminal_capture_state = None
        if send_succeeded is None:
            return True  # A live hook withheld the edit after preparation, without failing the stream.
        if not send_succeeded:
            self._nonterminal_send_failed(is_initial_send=is_initial_send)
            return False

        self._mark_first_visible_reply_if_needed(prepared_delivery.committed_state)
        self._shows_stream = True
        if not is_initial_send and self.event_id is not None:
            self.progress_delivered(progress, self.event_id)
        self._warmup_state.note_nonterminal_delivery(had_warmup_suffix=prepared_delivery.had_warmup_suffix)
        self._mark_delivery_committed(prepared_delivery)
        self._committed_live_seq = prepared_delivery.content.get(LIVE_CHECKPOINT_KEY, {}).get("seq", -1)
        self._mark_nonterminal_delivery(prepared_delivery, boundary_refresh=boundary_refresh)
        return True

    def _nonterminal_send_failed(self, *, is_initial_send: bool) -> None:
        """Handle a progress send Matrix did not accept: a failed create fails the stream, a failed edit does not.

        A progress edit is superseded by the next one, which carries the whole reply again, and the turn's answer lands
        through the terminal update. So an edit Matrix refused, as during a homeserver restart, costs nothing but
        itself: nothing is committed, so the next edit is still owed, and the throttle clock advances so an outage is
        retried at the update cadence rather than on every streamed token.
        """
        if is_initial_send and self.quiet_progress is None:
            msg = "Failed to send initial streaming message"
            raise RuntimeError(msg)
        logger.warning(
            "streaming_progress_edit_failed",
            event_id=self.event_id,
            room_id=self.room_id,
            detail="The stream continues; the next progress edit retries with the full reply.",
        )
        self.last_update = time.time()

    async def _progress_permitted(
        self,
        prepared_delivery: _PreparedStreamingDelivery,
        capture_completions: tuple[asyncio.Future[None], ...],
    ) -> bool:
        """Check the reply's records, then recheck live draft privacy after the await."""
        permission = await self.progress_write_ahead(_progress_state(prepared_delivery))
        if permission is ProgressPermission.SEND and not self.draft_progress_blocked:
            return True
        _complete_capture_completions(capture_completions)
        if permission is ProgressPermission.REFUSE:
            msg = "The reply's records refused this progress edit"
            raise RuntimeError(msg)
        return False

    def _should_send_prepared_nonterminal_edit(
        self,
        prepared_delivery: _PreparedStreamingDelivery,
    ) -> bool:
        """Return whether a prepared in-progress edit should hit Matrix now."""
        assert self.event_id is not None
        edit_content = build_edit_event_content(
            event_id=self.event_id,
            new_content=prepared_delivery.content,
            new_text=prepared_delivery.display_text,
        )
        return should_send_oversized_nonterminal_streaming_edit(
            room_id=self.room_id,
            original_event_id=self.event_id,
            edit_content=stamped(edit_content, self.provenance),
        )

    def _joined_mention_names(self, client: nio.AsyncClient | None = None) -> frozenset[str] | None:
        if client is None and self.live is not None:
            client = self.live.client
        return joined_mention_entity_names(client, self.room_id, self.config, self.runtime_paths)

    def _delivery_snapshot(
        self,
        *,
        client: nio.AsyncClient | None = None,
        allow_empty_progress: bool,
    ) -> _StreamingDeliverySnapshot | None:
        """Freeze all mutable stream state needed for one formatting pass."""
        warmup_suffix_lines = self._warmup_state.render_lines(show_tool_calls=self.show_tool_calls)
        if (
            not self.base_presentation.segments
            and not self.accumulated_text.strip()
            and not allow_empty_progress
            and not warmup_suffix_lines
        ):
            return None

        ai_run_version = self.ai_run_progress.snapshot_version() if self.ai_run_progress is not None else None
        span = _copy_span(self._span_answer())
        visible = self._visible_span(span)
        presentation = with_answer(self.base_presentation, visible)
        body, trace = self._body_and_trace(presentation, visible)
        return _StreamingDeliverySnapshot(
            config=self.config,
            runtime_paths=self.runtime_paths,
            span=span,
            presentation=presentation,
            body=body,
            visible_trace=trace,
            event_id=self.event_id,
            effective_thread_id=self.target.resolved_thread_id,
            reply_to_event_id=self.target.reply_to_event_id,
            latest_thread_event_id=self.latest_thread_event_id,
            room_mode=self.room_mode,
            extra_content=self._delivery_extra_content(),
            warmup_suffix_lines=tuple(warmup_suffix_lines),
            stream_status=self._resolve_stream_status(),
            markdown_renderer=self._render_markdown,
            allowed_entity_names=self._joined_mention_names(client),
            chars_since_last_update=self.chars_since_last_update,
            tool_trace_version=self._tool_trace_version,
            ai_run_version=ai_run_version,
        )

    def _active_model_payload(self) -> dict[str, str] | None:
        """Return the reply's current active model payload, if any."""
        if self.active_model is None:
            return None
        model = self.active_model()
        return dict(model) if model is not None else None

    def _provisional_ai_run_payload(self, fallback_model: Mapping[str, str] | None) -> dict[str, Any] | None:
        if self.ai_run_progress is None:
            return None
        return self.ai_run_progress.payload(fallback_model=fallback_model)

    def _apply_provisional_ai_run_metadata(
        self,
        extra_content: dict[str, Any],
        ai_run: dict[str, Any] | None,
        model: dict[str, str] | None,
    ) -> None:
        settled_model = ai_run.get("model") if ai_run is not None else None
        resolved_model = model if model is not None else (settled_model if isinstance(settled_model, dict) else None)
        provisional = self._provisional_ai_run_payload(resolved_model)
        if provisional is not None:
            extra_content[AI_RUN_METADATA_KEY] = provisional
        elif resolved_model is not None:
            extra_content.update(streaming_ai_run_content(resolved_model))
        elif ai_run is not None and "status" in ai_run:
            del extra_content[AI_RUN_METADATA_KEY]

    def _delivery_extra_content(self) -> dict[str, Any]:
        """Project provisional metadata onto a streaming progress write."""
        extra_content = deepcopy(dict(self.extra_content)) if self.extra_content is not None else {}
        settled = extra_content.get(AI_RUN_METADATA_KEY)
        self._apply_provisional_ai_run_metadata(
            extra_content,
            settled if isinstance(settled, dict) else None,
            self._active_model_payload(),
        )
        checkpoint = self.live.checkpoint() if self.live is not None else None
        if checkpoint is not None:
            extra_content[LIVE_CHECKPOINT_KEY] = checkpoint
        # Compactions show their running status on every durable write.
        compactions = self.compactions.content() if self.compactions is not None else None
        if compactions is not None:
            extra_content[COMPACTIONS_CONTENT_KEY] = compactions
        if self.resolved_in_turn is not None and self.resolved_in_turn():
            extra_content[RESOLVED_IN_TURN_KEY] = True
        if self.event_id is not None and not self.live_active and (reasoning := self._reasoning_content()) is not None:
            extra_content[REASONING_CONTENT_KEY] = reasoning
        if self.quiet_progress is not None:
            extra_content.update(self.quiet_progress)
        return extra_content

    def _reasoning_content(self) -> dict[str, Any] | None:
        if not self.reasoning_text.strip():
            return None
        seconds = self._reasoning_seconds
        if self._reasoning_segment_started_at is not None:
            seconds += time.monotonic() - self._reasoning_segment_started_at
        return {
            "text": self.reasoning_text,
            "duration_ms": round(seconds * 1000),
            "segments": [dict(segment) for segment in self._reasoning_segments],
        }

    def completion(self) -> StreamCompletion:
        """Capture the drained stream without performing any I/O."""
        ack = self._acknowledged_progress
        state: Literal["none", "placeholder_only", "visible_body"] = "none"
        body = None
        if ack is not None:
            state, body = ack.visible_body_state, ack.rendered_body
        elif self.event_id is not None and self.placeholder_progress_sent:
            state, body = "placeholder_only", PROGRESS_PLACEHOLDER
        span = _copy_span(self._span_answer())
        return StreamCompletion(
            span=span,
            event_id=self.event_id,
            terminal=self._terminal_answer(span),
            acknowledged_body=body,
            acknowledged_visible_state=state,
            reasoning_content=None if self.draft_progress_blocked else self._reasoning_content(),
            live_checkpoint=self.live.checkpoint() if self.live is not None else None,
            failed_reply=self._failed_reply,
            record_live_presentation=self.record_live_presentation if self.live is not None else None,
            audit_tool_trace=(
                tuple(self._presentation.tool_trace)
                if self.quiet_progress is not None and not self.show_tool_calls
                else ()
            ),
        )

    async def _prepare_delivery_async(
        self,
        *,
        client: nio.AsyncClient | None = None,
        allow_empty_progress: bool,
    ) -> _PreparedStreamingDelivery | None:
        """Prepare one outbound payload without blocking the event loop on formatting."""
        snapshot = self._delivery_snapshot(
            client=client,
            allow_empty_progress=allow_empty_progress,
        )
        if snapshot is None:
            return None
        return await asyncio.to_thread(_prepare_delivery_from_snapshot, snapshot)

    def _mark_delivery_committed(self, prepared: _PreparedStreamingDelivery) -> None:
        """Own the last non-terminal progress that actually reached Matrix."""
        committed_state = prepared.committed_state
        # Progress callbacks may retain the capture's mutable trace and team state.
        self._acknowledged_progress = replace(committed_state, span=_copy_span(committed_state.span))
        self.placeholder_progress_sent = committed_state.placeholder_progress_sent
        if self.visible_progress_callback is not None:
            self.visible_progress_callback(committed_state.rendered_body, prepared.visible_trace)

    def restore_last_delivered_state(self) -> None:
        """Discard buffered state that never reached Matrix after a delivery failure."""
        ack = self._acknowledged_progress
        self.accumulated_text = ack.span.text if ack is not None else ""
        self.tool_trace = deepcopy(list(ack.span.tool_trace)) if ack is not None else []
        self.presentation_state = self._committed_team_state(ack) if ack is not None else None
        self.chars_since_last_update = 0
        self.placeholder_progress_sent = ack.placeholder_progress_sent if ack is not None else False
        self._presentation.tool_trace_version += 1
        if ack is not None:
            self._acknowledged_progress = replace(ack, tool_trace_version=self._tool_trace_version)

    def has_uncommitted_ai_run(self) -> bool:
        """Return whether live provisional ``io.mindroom.ai_run`` metrics changed since the last committed edit."""
        ack = self._acknowledged_progress
        return (
            self.event_id is not None
            and self._shows_stream
            and self.ai_run_progress is not None
            and self.ai_run_progress.has_metrics()
            and (ack is None or self.ai_run_progress.snapshot_version() != ack.ai_run_version)
        )

    def has_uncommitted_presentation(self) -> bool:
        """Return whether buffered ordered presentation state has not reached Matrix."""
        ack = self._acknowledged_progress
        if ack is None:
            return bool(self.accumulated_text.strip() or self.tool_trace) or self.presentation_state is not None
        if self.accumulated_text != ack.span.text and _normalize_stream_accumulated_text(
            self.accumulated_text,
        ) != _normalize_stream_accumulated_text(ack.span.text):
            return True
        if self.presentation_state is not ack.span.team_state:
            matched = self._matched_presentation_state
            if matched is None or self.presentation_state is not matched[0] or ack.span.team_state is not matched[1]:
                if self.presentation_state != ack.span.team_state:
                    return True
                self._matched_presentation_state = (self.presentation_state, ack.span.team_state)
        if self._tool_trace_version == ack.tool_trace_version and len(self.tool_trace) == len(ack.span.tool_trace):
            return False
        return not _tool_traces_match(self.tool_trace, ack.span.tool_trace)

    async def record_live_presentation(self) -> None:
        """Record what live frames showed past the last progress edit, once a stream that ends early stopped them.

        Frames record nothing as they go, so a Stop, failure, or interruption, whose note the reply's span exit writes
        below what the reply's records say it shows, would drop what readers saw since the last edit. Nothing is sent:
        no write but that note may follow a committed Stop. Nothing is recorded once the last landed edit covers the last
        frame, as an edit that caught up with frames that stopped on their own does. Called once every progress task
        has exited, so no edit's write-ahead races this one. Best effort: records that defer, refuse, or fail it leave
        the note below the last edit.
        """
        if (
            self.draft_progress_blocked
            or self.live is None
            or self._committed_live_seq >= self.live.seq
            or not self.has_uncommitted_presentation()
        ):
            return
        try:
            prepared = await self._prepare_delivery_async(allow_empty_progress=False)
            if prepared is not None and not self.draft_progress_blocked:
                await self.progress_write_ahead(_progress_state(prepared), shown_live=True)
        except Exception:
            logger.warning(
                "live_presentation_not_recorded",
                event_id=self.event_id,
                room_id=self.room_id,
                exc_info=True,
            )

    def require_committed_presentation(self) -> None:
        """Raise unless the current ordered presentation was acknowledged."""
        if self.has_uncommitted_presentation():
            msg = "Stream suspension presentation was not acknowledged"
            raise RuntimeError(msg)

    def committed_presentation(self) -> StreamingPresentation:
        """Return the canonical text and trace behind the latest successful update, with its projected wire body."""
        ack = self._acknowledged_progress
        if ack is None:
            return StreamingPresentation(response_text="")
        # An empty placeholder can give way to the approval wait message.
        has_body = ack.visible_body_state == "visible_body" or not ack.placeholder_progress_sent
        return StreamingPresentation(
            response_text=ack.span.text.rstrip(),
            acknowledged_body=ack.rendered_body if has_body else None,
            tool_trace=deepcopy(ack.span.tool_trace),
            state=self._committed_team_state(ack),
        )

    @staticmethod
    def _committed_team_state(ack: _CommittedDeliveryState) -> dict[str, object] | None:
        return deepcopy(dict(ack.span.team_state)) if ack.span.team_state is not None else None

    def _resolve_stream_status(self) -> str:
        """Return the progress status for a create or edit."""
        if self.event_id is None:
            return STREAM_STATUS_PENDING
        return STREAM_STATUS_STREAMING

    def _mark_first_visible_reply_if_needed(self, delivered_state: _CommittedDeliveryState) -> None:
        """Mark first visible reply timing from the payload acknowledged by Matrix."""
        if self.pipeline_timing is None:
            return
        if delivered_state.visible_body_state == "placeholder_only":
            self.pipeline_timing.mark_first_visible_reply("placeholder")
            return
        self.pipeline_timing.mark_first_visible_reply("stream_update", substantive=True)

    async def _send_initial_content(
        self,
        client: nio.AsyncClient,
        *,
        content: dict[str, Any],
        display_text: str,
        progress: ProgressState,
    ) -> bool:
        """Send the initial streaming event."""
        assert self.initial_send is not None, "only a stream that owns its reply's create sends a new event"
        delivered = await self.initial_send(client, self.room_id, content, display_text, progress=progress)
        if delivered is None:
            return False
        self.event_id = delivered.event_id
        if self.visible_event_id_callback is not None:
            self.visible_event_id_callback(delivered.event_id)
        logger.debug("Initial streaming message sent", event_id=self.event_id)
        return True

    async def _edit_existing_content(
        self,
        client: nio.AsyncClient,
        *,
        content: dict[str, Any],
        display_text: str,
        progress: ProgressState,
    ) -> bool | None:
        """Send one streaming edit, or return ``None`` if a live hook withheld it."""
        assert self.event_id is not None
        withheld = False

        def write_allowed() -> bool:
            nonlocal withheld
            withheld = self.draft_progress_blocked
            return not withheld

        delivered = await edit_message_result(
            client,
            self.room_id,
            self.event_id,
            content,
            display_text,
            provenance=self.provenance,
            transient_failure_recoverable=True,
            message_type=SILENT_SCHEDULE_RUN_EVENT_TYPE if self.quiet_progress is not None else "m.room.message",
            write_allowed=write_allowed if self.withhold_draft is not None else None,
        )
        if delivered is None and withheld:
            return None
        if delivered is not None and self.compactions is not None and not progress.placeholder_only:
            await self.compactions.mark_delivered(delivered.content_sent.get(COMPACTIONS_CONTENT_KEY))
        return delivered is not None

    async def _direct_transport_allowed(self) -> bool:
        """Return whether an edit that is not a turn's answer may still be sent."""
        if self.transport_is_current is None:
            return True
        if await self.transport_is_current():
            return True
        self._transport_ended = True
        logger.info(
            "streaming_transport_stopped_for_ended_membership",
            room_id=self.room_id,
            event_id=self.event_id,
        )
        return False


def _merge_prior_delta_at(existing: float | None, incoming: float | None) -> float | None:
    """Keep the oldest unsent delta timestamp across merged delivery requests."""
    if existing is None:
        return incoming
    if incoming is None:
        return existing
    return min(existing, incoming)


@dataclass(frozen=True, slots=True)
class _DeliveryRequest:
    """One non-terminal stream delivery request for the single delivery owner."""

    progress_hint: bool = False
    force_refresh: bool = False
    boundary_refresh: bool = False
    phase_boundary_flush: bool = False
    allow_empty_progress: bool = False
    prior_delta_at: float | None = None
    boundary_refresh_prior_delta_at: float | None = None
    capture_completion: asyncio.Future[None] | None = None


_STREAM_DELIVERY_PENDING_OPTIONAL_REQUEST_LIMIT = 32


def _raise_progress_delivery_error(error: Exception) -> NoReturn:
    """Raise a stored worker-progress delivery error from a helper."""
    raise error


def _queue_delivery_request(
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
    *,
    progress_hint: bool = False,
    force_refresh: bool = False,
    boundary_refresh: bool = False,
    phase_boundary_flush: bool = False,
    allow_empty_progress: bool = False,
    prior_delta_at: float | None = None,
    boundary_refresh_prior_delta_at: float | None = None,
    wait_for_capture: bool = False,
) -> asyncio.Future[None] | None:
    """Queue one non-terminal delivery request for the single delivery owner."""
    required_delivery = (
        wait_for_capture or force_refresh or boundary_refresh or phase_boundary_flush or allow_empty_progress
    )
    queue_size = delivery_queue.qsize()
    if not required_delivery and queue_size >= _STREAM_DELIVERY_PENDING_OPTIONAL_REQUEST_LIMIT:
        emit_timing_event(
            "Dispatch tool delivery timing",
            phase="dropped_superseded",
            queue_size=queue_size,
            progress_hint=progress_hint,
            force_refresh=force_refresh,
            boundary_refresh=boundary_refresh,
            phase_boundary_flush=phase_boundary_flush,
            allow_empty_progress=allow_empty_progress,
            wait_for_capture=False,
        )
        return None
    capture_completion = asyncio.get_running_loop().create_future() if wait_for_capture else None
    request = _DeliveryRequest(
        progress_hint=progress_hint,
        force_refresh=force_refresh,
        boundary_refresh=boundary_refresh,
        phase_boundary_flush=phase_boundary_flush,
        allow_empty_progress=allow_empty_progress,
        prior_delta_at=prior_delta_at,
        boundary_refresh_prior_delta_at=(
            (prior_delta_at if boundary_refresh_prior_delta_at is None else boundary_refresh_prior_delta_at)
            if boundary_refresh
            else None
        ),
        capture_completion=capture_completion,
    )
    delivery_queue.put_nowait(request)
    emit_timing_event(
        "Dispatch tool delivery timing",
        phase="queued",
        queue_size=delivery_queue.qsize(),
        progress_hint=progress_hint,
        force_refresh=force_refresh,
        boundary_refresh=boundary_refresh,
        phase_boundary_flush=phase_boundary_flush,
        allow_empty_progress=allow_empty_progress,
        wait_for_capture=wait_for_capture,
    )
    return capture_completion


async def _flush_phase_boundary_if_needed(
    streaming: _StreamingResponse,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> None:
    """Flush any buffered visible text before mutating the next phase."""
    if streaming.chars_since_last_update == 0:
        return
    inflight_capture = streaming.matching_inflight_nonterminal_capture()
    if inflight_capture is not None:
        await inflight_capture
        return
    completion = _queue_delivery_request(
        delivery_queue,
        phase_boundary_flush=True,
        wait_for_capture=True,
    )
    assert completion is not None
    await completion


async def _consume_streaming_chunks(  # noqa: C901 - one branch per chunk or delivery trigger
    response_stream: AsyncIterator[StreamInputChunk],
    streaming: _StreamingResponse,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> None:
    """Reduce stream chunks and schedule the resulting progress updates."""
    # Close the producer in this task, so a Stop or shutdown reaches the turn driver here, not at garbage collection.
    async with closing_async_stream(response_stream):
        async for chunk in response_stream:
            if isinstance(chunk, ReasoningDelta | ReasoningReset):
                reset = isinstance(chunk, ReasoningReset)
                if isinstance(chunk, ReasoningReset):
                    streaming.discard_open_reasoning_segment()
                else:
                    streaming.add_reasoning(chunk.text, started_at=chunk.started_at)
                if streaming.event_id is not None and streaming._shows_stream and not streaming.live_active:
                    _queue_delivery_request(
                        delivery_queue,
                        progress_hint=not reset,
                        force_refresh=reset,
                        allow_empty_progress=reset,
                    )
                continue
            if not isinstance(chunk, ToolProgress):
                streaming.end_reasoning_segment()
            hidden_start = isinstance(chunk, ToolStarted) and not streaming.show_tool_calls
            if hidden_start:
                await _flush_phase_boundary_if_needed(streaming, delivery_queue)
            prior_delta_at = streaming.last_delta_at
            weights = streaming.apply_chunk(chunk)
            if hidden_start:
                cleared_failures = any(
                    warmup.last_event.phase == "failed" for warmup in streaming._warmup_state.active_warmups.values()
                )
                streaming._warmup_state.clear_terminal_failures()
                _queue_delivery_request(
                    delivery_queue,
                    force_refresh=cleared_failures,
                    progress_hint=not cleared_failures,
                    allow_empty_progress=cleared_failures and not streaming.accumulated_text.strip(),
                )
            elif isinstance(chunk, ToolCompleted):
                _queue_delivery_request(
                    delivery_queue,
                    progress_hint=weights is None,
                    prior_delta_at=prior_delta_at if weights else None,
                )
            elif weights is not None:
                streaming._warmup_state.clear_terminal_failures()
                boundary = isinstance(chunk, ToolStarted)
                capture = _queue_delivery_request(
                    delivery_queue,
                    boundary_refresh=boundary,
                    prior_delta_at=prior_delta_at,
                    boundary_refresh_prior_delta_at=streaming.last_delta_at if boundary else None,
                    wait_for_capture=boundary
                    and streaming.replaces_text
                    and streaming.matching_inflight_nonterminal_capture() is None,
                )
                if capture is not None:
                    await capture
            elif isinstance(chunk, TextDelta):
                _queue_delivery_request(delivery_queue, progress_hint=True)


async def _drain_worker_progress_events(
    streaming: _StreamingResponse,
    queue: asyncio.Queue[WorkerProgressEvent],
    pump: WorkerProgressPump,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> None:
    """Apply worker progress events to side-band state and refresh the current stream body."""
    while True:
        event = await queue.get()
        if pump.shutdown.is_set():
            return
        if streaming._warmup_state.apply_event(event):
            if pump.shutdown.is_set():
                return
            should_refresh = (
                streaming._warmup_state.needs_warmup_clear_edit
                or bool(streaming.accumulated_text.strip())
                or bool(streaming._warmup_state.active_warmups)
                or event.progress.phase == "failed"
            )
            if not should_refresh:
                continue
            # Shown at once rather than throttled: a backend reports only a few phases, so a notice the throttle
            # dropped would stay hidden until the next phase, seconds later.
            _queue_delivery_request(
                delivery_queue,
                force_refresh=True,
                allow_empty_progress=not streaming.accumulated_text.strip(),
            )


async def _drive_stream_delivery(  # noqa: C901, PLR0912
    client: nio.AsyncClient,
    streaming: _StreamingResponse,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> None:
    """Own all non-terminal stream sends and edits from one supervised task."""
    stop_after_current = False

    while True:
        request = await delivery_queue.get()
        if request is None:
            return

        merged_request = request
        phase_boundary_capture_completions = (
            [request.capture_completion]
            if request.phase_boundary_flush and request.capture_completion is not None
            else []
        )
        boundary_refresh_capture_completions = (
            [request.capture_completion] if request.boundary_refresh and request.capture_completion is not None else []
        )
        while True:
            try:
                next_request = delivery_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if next_request is None:
                stop_after_current = True
                break
            if next_request.phase_boundary_flush and next_request.capture_completion is not None:
                phase_boundary_capture_completions.append(next_request.capture_completion)
            if next_request.boundary_refresh and next_request.capture_completion is not None:
                boundary_refresh_capture_completions.append(next_request.capture_completion)
            merged_request = _DeliveryRequest(
                progress_hint=merged_request.progress_hint or next_request.progress_hint,
                force_refresh=merged_request.force_refresh or next_request.force_refresh,
                boundary_refresh=merged_request.boundary_refresh or next_request.boundary_refresh,
                phase_boundary_flush=merged_request.phase_boundary_flush or next_request.phase_boundary_flush,
                allow_empty_progress=merged_request.allow_empty_progress or next_request.allow_empty_progress,
                prior_delta_at=_merge_prior_delta_at(
                    merged_request.prior_delta_at,
                    next_request.prior_delta_at,
                ),
                boundary_refresh_prior_delta_at=(
                    next_request.boundary_refresh_prior_delta_at
                    if next_request.boundary_refresh_prior_delta_at is not None
                    else merged_request.boundary_refresh_prior_delta_at
                ),
            )

        try:
            if merged_request.phase_boundary_flush and (
                streaming.chars_since_last_update > 0 and streaming.accumulated_text.strip()
            ):
                await streaming._send_or_edit_message(
                    client,
                    capture_completions=tuple(phase_boundary_capture_completions),
                )
            else:
                _complete_capture_completions(tuple(phase_boundary_capture_completions))
            # While frames carry progress, an immediate refresh or tool boundary waits for the next checkpoint, unless
            # a writer waits for its capture.
            live_checkpoints_only = streaming.live_active and not boundary_refresh_capture_completions
            if merged_request.force_refresh and not live_checkpoints_only:
                await streaming._send_or_edit_message(
                    client,
                    allow_empty_progress=merged_request.allow_empty_progress,
                    boundary_refresh=merged_request.boundary_refresh,
                    capture_completions=tuple(boundary_refresh_capture_completions),
                )
            elif merged_request.boundary_refresh and not live_checkpoints_only:
                current_time = time.time()
                visible_delta_since_last_boundary_refresh = (
                    merged_request.boundary_refresh_prior_delta_at is not None
                    and streaming.last_boundary_refresh_at is not None
                    and merged_request.boundary_refresh_prior_delta_at >= streaming.last_boundary_refresh_at
                )
                should_send_boundary_refresh = (
                    streaming.event_id is None
                    or streaming.last_boundary_refresh_at is None
                    or bool(boundary_refresh_capture_completions)
                    or visible_delta_since_last_boundary_refresh
                    or (current_time - streaming.last_boundary_refresh_at) >= streaming.progress_update_interval
                )
                if should_send_boundary_refresh:
                    await streaming._send_or_edit_message(
                        client,
                        allow_empty_progress=merged_request.allow_empty_progress,
                        boundary_refresh=True,
                        capture_completions=tuple(boundary_refresh_capture_completions),
                    )
                else:
                    await streaming._throttled_send(
                        client,
                        progress_hint=True,
                        prior_delta_at=merged_request.prior_delta_at,
                    )
            elif not merged_request.phase_boundary_flush:
                await streaming._throttled_send(
                    client,
                    progress_hint=merged_request.progress_hint,
                    prior_delta_at=merged_request.prior_delta_at,
                )
        except Exception as exc:
            for capture_completion in [
                *phase_boundary_capture_completions,
                *boundary_refresh_capture_completions,
            ]:
                if not capture_completion.done():
                    capture_completion.set_exception(exc)
            raise

        if stop_after_current:
            return


async def _await_task_exit(task: asyncio.Task[None]) -> asyncio.CancelledError | None:
    """Wait until one task has exited, returning a cancellation of the waiter observed meanwhile."""
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as error:
            cancelled = error
            task.cancel()
    return cancelled


def _task_error(task: asyncio.Task[None]) -> Exception | None:
    """Return the error one exited task raised, or ``None`` when it returned or was cancelled."""
    if task.cancelled():
        return None
    error = task.exception()
    return error if isinstance(error, Exception) else None


async def _stop_progress_tasks(
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
    delivery_task: asyncio.Task[None],
    progress_task: asyncio.Task[None],
    pump: WorkerProgressPump,
    *,
    live_task: asyncio.Task[None] | None,
    event_id: str | None,
    room_id: str,
) -> tuple[Exception | None, Exception | None]:
    """End both progress tasks before the caller's next write, and return the progress drain's and delivery's errors.

    Queued and in-flight progress edits get until the drain deadline to land, so
    they land before the terminal update. A cancellation of the caller, or a
    drain past its deadline, cancels them instead, and the wait continues until
    both tasks have really exited: an edit still in flight could otherwise land
    after the caller's terminal update or note. Live frames stop first, without
    draining: they are best effort, and none may follow the terminal update. Waiting for that exit is safe:
    nothing either task awaits swallows cancellation, and the longest a
    cancelled task takes to exit is a Matrix request already in flight, which
    times out, or a journal statement already running, which the journal lets
    finish before the cancellation propagates. A cancellation of the caller
    seen meanwhile is re-raised once both tasks exited, after logging the
    errors the caller then never sees.
    """
    cancelled = None
    if live_task is not None:
        live_task.cancel()
        cancelled = await _await_task_exit(live_task)
        if (live_error := _task_error(live_task)) is not None:
            logger.warning("Live frames failed", event_id=event_id, room_id=room_id, error=str(live_error))
    pump.shutdown.set()
    progress_task.cancel()
    cancelled = await _await_task_exit(progress_task) or cancelled
    if cancelled is None and not delivery_task.done():
        delivery_queue.put_nowait(None)
        try:
            await asyncio.wait({delivery_task}, timeout=_STREAM_DELIVERY_DRAIN_TIMEOUT_SECONDS)
        except asyncio.CancelledError as error:
            cancelled = error
        if cancelled is None and not delivery_task.done():
            logger.warning(
                "Progress edits did not drain before terminal delivery; cancelling them",
                event_id=event_id,
                room_id=room_id,
            )
    delivery_task.cancel()
    cancelled = await _await_task_exit(delivery_task) or cancelled
    errors = (_task_error(progress_task), _task_error(delivery_task))
    if cancelled is not None:
        _log_progress_task_errors(errors, event_id=event_id, room_id=room_id)
        raise cancelled
    return errors


def _log_progress_task_errors(
    errors: tuple[Exception | None, Exception | None],
    *,
    event_id: str | None,
    room_id: str,
    reported: Exception | None = None,
) -> None:
    """Log each progress task's error except the one the caller ``reported`` itself."""
    for error in errors:
        if error is not None and error is not reported:
            logger.warning(
                "Progress edits stopped before terminal delivery",
                event_id=event_id,
                room_id=room_id,
                error=str(error),
            )


async def _cancel_stream_task(task: asyncio.Task[None]) -> None:
    """Cancel one stream supervision task and let it unwind, discarding its outcome.

    A process shutdown that cancelled the supervising task hands the task to the successor runtime too, which the turn
    driver it runs reads.
    """
    if task.done():
        with suppress(asyncio.CancelledError, Exception):
            await task
        return
    request_task_cancel(task, process_shutdown=current_task_is_process_shutdown())
    with suppress(asyncio.CancelledError, Exception):
        await asyncio.wait_for(task, timeout=0.5)


async def _handle_auxiliary_task_completion(
    done_tasks: set[asyncio.Task[None]],
    task: asyncio.Task[None] | None,
    *,
    stream_task: asyncio.Task[None],
    monitored_tasks: set[asyncio.Task[None]],
    delivery_task: asyncio.Task[None] | None,
) -> bool:
    """Surface one auxiliary-task failure through the normal streaming contract."""
    if task is None or task not in done_tasks:
        return False

    if task.cancelled():
        await _cancel_stream_task(stream_task)
        raise asyncio.CancelledError

    task_error = task.exception()
    if task_error is not None:
        await _cancel_stream_task(stream_task)
        if not isinstance(task_error, Exception):
            raise task_error
        if task is delivery_task:
            _raise_nonterminal_delivery_error(task_error)
        raise task_error

    monitored_tasks.discard(task)
    return True


def _start_live_frames(
    client: nio.AsyncClient,
    streaming: _StreamingResponse,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> asyncio.Task[None] | None:
    """Start the reply's live frames, unless the operator switched them off."""
    if not streaming.config.defaults.streaming.live_frames:
        return None
    return asyncio.create_task(_run_live_frames(client, streaming, delivery_queue))


async def _run_live_frames(
    client: nio.AsyncClient,
    streaming: _StreamingResponse,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> None:
    """Publish the reply's live frames and schedule its durable checkpoints while they run."""
    if not await homeserver_relays_live_frames(runtime_matrix_homeserver(streaming.runtime_paths)):
        return
    streaming.live = LivePublisher(client=client, room_id=streaming.room_id)
    last_checkpoint_request = 0.0

    def schedule_checkpoint() -> None:
        # Frames make the durable reply a checkpoint every update interval, even while nothing else asks for an edit,
        # as during a long tool call.
        nonlocal last_checkpoint_request
        now = time.time()
        if (
            streaming.live_active
            and now - max(streaming.last_update, last_checkpoint_request) >= streaming.update_interval
            and (
                streaming.has_uncommitted_presentation()
                or streaming.has_uncommitted_ai_run()
                or streaming._warmup_state.active_warmups
                or streaming._warmup_state.needs_warmup_clear_edit
            )
        ):
            last_checkpoint_request = now
            _queue_delivery_request(delivery_queue)

    def catch_up_after_frames_stopped() -> None:
        # Frames stopped, so the durable reply catches up at once and resumes the ordinary cadence; reasoning alone is
        # worth the edit.
        _queue_delivery_request(
            delivery_queue,
            force_refresh=True,
            allow_empty_progress=bool(streaming.reasoning_text.strip()),
        )

    await streaming.live.run(
        current=streaming.live_state,
        on_tick=schedule_checkpoint,
        on_stopped=catch_up_after_frames_stopped,
    )


async def _show_placeholder_when_ready(
    streaming: _StreamingResponse,
    placeholder_ready: Callable[[], Awaitable[bool]],
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
) -> None:
    """Show the progress placeholder once a reply that started hidden may become visible."""
    if await placeholder_ready() and streaming.event_id is None and not streaming.accumulated_text.strip():
        _queue_delivery_request(delivery_queue, force_refresh=True, allow_empty_progress=True)


async def _consume_stream_with_progress_supervision(
    response_stream: AsyncIterator[StreamInputChunk],
    streaming: _StreamingResponse,
    progress_task: asyncio.Task[None] | None,
    delivery_task: asyncio.Task[None] | None,
    delivery_queue: asyncio.Queue[_DeliveryRequest | None],
    placeholder_ready: Callable[[], Awaitable[bool]] | None,
) -> None:
    """Abort chunk consumption as soon as the worker-progress drain fails."""
    stream_task = asyncio.create_task(_consume_streaming_chunks(response_stream, streaming, delivery_queue))
    placeholder_task = (
        None
        if placeholder_ready is None
        else asyncio.create_task(_show_placeholder_when_ready(streaming, placeholder_ready, delivery_queue))
    )
    monitored_tasks: set[asyncio.Task[None]] = {stream_task}
    if progress_task is not None:
        monitored_tasks.add(progress_task)
    if delivery_task is not None:
        monitored_tasks.add(delivery_task)

    try:
        while True:
            done, _pending = await asyncio.wait(monitored_tasks, return_when=asyncio.FIRST_COMPLETED)

            if await _handle_auxiliary_task_completion(
                done,
                progress_task,
                stream_task=stream_task,
                monitored_tasks=monitored_tasks,
                delivery_task=delivery_task,
            ):
                progress_task = None

            if await _handle_auxiliary_task_completion(
                done,
                delivery_task,
                stream_task=stream_task,
                monitored_tasks=monitored_tasks,
                delivery_task=delivery_task,
            ):
                delivery_task = None

            if stream_task in done:
                await stream_task
                return
    finally:
        await _cancel_stream_task(stream_task)
        if placeholder_task is not None:
            # Stop before delivery shuts down so a late approval never queues a placeholder.
            await _cancel_stream_task(placeholder_task)


async def send_streaming_response(  # noqa: C901, PLR0912, PLR0915
    client: nio.AsyncClient,
    target: MessageTarget,
    config: Config,
    runtime_paths: RuntimePaths,
    response_stream: AsyncIterator[StreamInputChunk],
    *,
    initial_send: InitialSend,
    progress_write_ahead: ProgressWriteAhead,
    progress_delivered: ProgressDelivered,
    replaces_text: bool = False,
    existing_event_id: str | None = None,
    adopt_existing_placeholder: bool = False,
    show_tool_calls: bool = True,
    provenance: TurnOutput,
    extra_content: Mapping[str, Any] | None = None,
    compactions: ReplyCompactions | None = None,
    active_model: Callable[[], Mapping[str, str] | None] | None = None,
    ai_run_progress: ReplyAiRunProgress | None = None,
    pipeline_timing: DispatchPipelineTiming | None = None,
    visible_event_id_callback: Callable[[str], None] | None = None,
    visible_progress_callback: Callable[[str, Sequence[ToolTraceEntry]], None] | None = None,
    pending_mid_turn_callback: Callable[[], tuple[dict[str, str], ...]] | None = None,
    latest_thread_event_id: str | None = None,
    transport_is_current: Callable[[], Awaitable[bool]] | None = None,
    base_presentation: Presentation | None = None,
    span_id: str | None = None,
    placeholder_ready: Callable[[], Awaitable[bool]] | None = None,
    hold_no_reply: bool = False,
    quiet_progress: Mapping[str, Any] | None = None,
    withhold_draft: Callable[[], bool] | None = None,
    resolved_in_turn: Callable[[], bool] | None = None,
) -> StreamCompletion:
    """Stream chunks to a Matrix room and return the drained presentation for terminal delivery.

    ``base_presentation`` is what earlier spans left on the reply. ``placeholder_ready``
    resolves ``True`` once a reply that started without a placeholder may show one.
    ``compactions`` records the reply's automatic compactions, which every write and frame of the stream shows.
    """
    sc = config.defaults.streaming
    streaming = _StreamingResponse(
        target=target,
        config=config,
        runtime_paths=runtime_paths,
        latest_thread_event_id=latest_thread_event_id,
        show_tool_calls=show_tool_calls,
        replaces_text=replaces_text,
        hold_no_reply=hold_no_reply,
        quiet_progress=quiet_progress,
        withhold_draft=withhold_draft,
        provenance=provenance,
        extra_content=extra_content,
        update_interval=sc.update_interval,
        min_update_interval=sc.min_update_interval,
        interval_ramp_seconds=sc.interval_ramp_seconds,
        max_idle=sc.max_idle,
        pipeline_timing=pipeline_timing,
        visible_event_id_callback=visible_event_id_callback,
        visible_progress_callback=visible_progress_callback,
        pending_mid_turn_callback=pending_mid_turn_callback,
        transport_is_current=transport_is_current,
        base_presentation=base_presentation if base_presentation is not None else Presentation(),
        span_id=span_id,
        compactions=compactions,
        active_model=active_model,
        ai_run_progress=ai_run_progress,
        resolved_in_turn=resolved_in_turn,
        initial_send=initial_send,
        progress_write_ahead=progress_write_ahead,
        progress_delivered=progress_delivered,
    )

    # Ensure the first chunk triggers an initial send immediately
    streaming.last_update = float("-inf")

    if existing_event_id:
        streaming.event_id = existing_event_id
        if visible_event_id_callback is not None:
            visible_event_id_callback(existing_event_id)
        streaming.placeholder_progress_sent = adopt_existing_placeholder
        # An adopted placeholder already shows this stream, so frames carry a model that thinks before it answers.
        streaming._shows_stream = adopt_existing_placeholder

    worker_progress_queue: asyncio.Queue[WorkerProgressEvent] = asyncio.Queue()
    delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
    task_errors: tuple[Exception | None, Exception | None] = (None, None)
    with worker_progress_pump_scope(asyncio.get_running_loop(), worker_progress_queue) as pump:
        delivery_task = asyncio.create_task(_drive_stream_delivery(client, streaming, delivery_queue))
        progress_task = asyncio.create_task(
            _drain_worker_progress_events(streaming, worker_progress_queue, pump, delivery_queue),
        )
        live_task = _start_live_frames(client, streaming, delivery_queue)
        if compactions is not None:
            # A compaction anchors after the tool calls shown so far. Its entries ride on the writes the stream makes
            # anyway and on its live frames; a change alone never asks for a durable write.
            compactions.bind(streaming)
        try:
            try:
                await _consume_stream_with_progress_supervision(
                    response_stream,
                    streaming,
                    progress_task,
                    delivery_task,
                    delivery_queue,
                    placeholder_ready,
                )
            finally:
                # However consumption ended, both tasks stop here, once, before the stream finalizes or raises.
                task_errors = await _stop_progress_tasks(
                    delivery_queue,
                    delivery_task,
                    progress_task,
                    pump,
                    live_task=live_task,
                    event_id=streaming.event_id,
                    room_id=target.room_id,
                )
            progress_error, delivery_error = task_errors
            if progress_error is not None:
                _raise_progress_delivery_error(progress_error)
            if delivery_error is not None:
                _raise_nonterminal_delivery_error(delivery_error)
        except asyncio.CancelledError as exc:
            _log_progress_task_errors(task_errors, event_id=streaming.event_id, room_id=target.room_id)
            log_cancelled_response(
                logger,
                exc=exc,
                message_id=streaming.event_id,
                restart_message="Streaming response interrupted by sync restart",
                user_stop_message="Streaming response cancelled by user",
                interrupted_message="Streaming response interrupted — traceback for diagnosis",
            )
            # The stream writes no ending of its own: the reply's span exit notes the cancellation below what the
            # reply's records say it shows.
            await streaming.record_live_presentation()
            raise
        except StreamingLifecycleSuspensionError as exc:
            _log_progress_task_errors(task_errors, event_id=streaming.event_id, room_id=target.room_id)
            if streaming.quiet_progress is not None:
                # A public pause does not depend on delivery of the quiet checkpoint. A team already
                # hands over its canonical document; an agent hands over the ordered stream and tool markers.
                if not streaming.replaces_text:
                    span = streaming._span_answer()
                    exc.capture_presentation(
                        StreamingPresentation(response_text=span.text.rstrip(), tool_trace=span.tool_trace),
                    )
                raise
            if (delivery_error := task_errors[1]) is not None:
                raise PausePresentationError(delivery_error) from delivery_error
            if streaming.has_uncommitted_presentation():
                try:
                    await streaming._send_or_edit_message(
                        client,
                        force_nonterminal_delivery=True,
                    )
                    streaming.require_committed_presentation()
                except Exception as flush_error:
                    streaming.restore_last_delivered_state()
                    suspension_error = RuntimeError(f"Stream suspension presentation delivery failed: {flush_error}")
                    raise PausePresentationError(suspension_error) from flush_error
            exc.capture_presentation(streaming.committed_presentation())
            raise
        except Exception as exc:
            error = exc.error if isinstance(exc, _NonTerminalDeliveryError) else exc
            logger.exception("Streaming response failed", error=str(error))
            _log_progress_task_errors(task_errors, event_id=streaming.event_id, room_id=target.room_id, reported=error)
            # The stream writes no ending of its own: the reply's span exit notes the failure.
            await streaming.record_live_presentation()
            raise StreamingDeliveryError(error) from error
        finally:
            if compactions is not None:
                compactions.unbind()

    streaming.end_reasoning_segment()
    streaming._warmup_state.clear_for_terminal_transition()
    return streaming.completion()


@asynccontextmanager
async def stream_progress_edits(  # noqa: C901 - Keep the publisher in the scope that owns its delivery tasks.
    client: nio.AsyncClient,
    target: MessageTarget,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    event_id: str,
    show_tool_calls: bool,
    hold_no_reply: bool = False,
    quiet_progress: Mapping[str, Any] | None = None,
    withhold_draft: Callable[[], bool] | None = None,
    progress_write_ahead: ProgressWriteAhead,
    progress_delivered: ProgressDelivered,
    provenance: TurnOutput,
    extra_content: dict[str, Any] | None = None,
    active_model: Callable[[], Mapping[str, str] | None] | None = None,
    ai_run_progress: ReplyAiRunProgress | None = None,
    visible_progress_callback: Callable[[str, Sequence[ToolTraceEntry]], None] | None = None,
    pending_mid_turn_callback: Callable[[], tuple[dict[str, str], ...]] | None = None,
    transport_is_current: Callable[[], Awaitable[bool]] | None = None,
    base_presentation: Presentation | None = None,
    span_id: str | None = None,
) -> AsyncIterator[ProgressStream]:
    """Stream progress into one existing reply whose terminal update belongs to the caller.

    Each publication is the caller's complete presentation. Appended text is
    throttled like ordinary streamed deltas, a visible tool-trace change is a
    tool boundary delivered like a streamed tool event, and any other change
    counts as one in-place mutation. The first publication is delivered at
    once, so the reply leaves whatever state it showed before. Worker warm-up
    progress is shown as in ordinary streaming. Progress is transport only: a
    progress edit Matrix fails is resent in full by the next one, and an edit
    the reply's records refuse, or one that raises, stops later progress; none
    fails the caller, whose terminal delivery still owns the reply. Leaving the scope waits until no
    progress edit is in flight, even across cancellation, so the caller's
    terminal update can never race one.
    """
    stream_config = config.defaults.streaming
    streaming = _StreamingResponse(
        target=target,
        config=config,
        runtime_paths=runtime_paths,
        event_id=event_id,
        base_presentation=base_presentation if base_presentation is not None else Presentation(),
        span_id=span_id,
        last_update=float("-inf"),
        update_interval=stream_config.update_interval,
        min_update_interval=stream_config.min_update_interval,
        interval_ramp_seconds=stream_config.interval_ramp_seconds,
        max_idle=stream_config.max_idle,
        show_tool_calls=show_tool_calls,
        hold_no_reply=hold_no_reply,
        quiet_progress=quiet_progress,
        withhold_draft=withhold_draft,
        placeholder_progress_sent=quiet_progress is not None,
        provenance=provenance,
        extra_content=extra_content,
        active_model=active_model,
        ai_run_progress=ai_run_progress,
        visible_progress_callback=visible_progress_callback,
        pending_mid_turn_callback=pending_mid_turn_callback,
        transport_is_current=transport_is_current,
        progress_write_ahead=progress_write_ahead,
        progress_delivered=progress_delivered,
    )
    streaming._shows_stream = quiet_progress is not None
    published = False

    worker_progress_queue: asyncio.Queue[WorkerProgressEvent] = asyncio.Queue()
    delivery_queue: asyncio.Queue[_DeliveryRequest | None] = asyncio.Queue()
    with worker_progress_pump_scope(asyncio.get_running_loop(), worker_progress_queue) as pump:
        delivery_task = asyncio.create_task(_drive_stream_delivery(client, streaming, delivery_queue))
        progress_task = asyncio.create_task(
            _drain_worker_progress_events(streaming, worker_progress_queue, pump, delivery_queue),
        )
        live_task = _start_live_frames(client, streaming, delivery_queue)

        async def publish(chunk: StructuredStreamChunk) -> None:
            nonlocal published
            if delivery_task.done():
                return
            if chunk.presentation_state is not None:
                streaming.presentation_state = deepcopy(chunk.presentation_state)
            if chunk.tool_progress is not None:
                # Only live frames show it; no write carries it.
                streaming._presentation.replace_tool_progress(chunk.tool_progress)
            # Callers keep mutating their trace entries; hold an owned copy of the published state.
            trace = chunk.tool_trace
            trace_changed = (
                trace is not None
                and (quiet_progress is None or show_tool_calls)
                and streaming._presentation.replace_tool_trace(trace)
            )
            if not published:
                published = True
                streaming.accumulated_text = chunk.content
                _queue_delivery_request(delivery_queue, force_refresh=True, allow_empty_progress=True)
                return
            text = chunk.content
            boundary_refresh = trace_changed and streaming.show_tool_calls
            if text == streaming.accumulated_text and not boundary_refresh:
                if streaming.has_uncommitted_ai_run():
                    _queue_delivery_request(delivery_queue, progress_hint=True)
                return
            if not text:
                return

            streaming._warmup_state.clear_terminal_failures()
            prior_delta_at = streaming.last_delta_at
            if text.startswith(streaming.accumulated_text):
                # A nonempty trace-only refresh still samples the clock once, with zero new chars.
                streaming._append_incremental_text(text[len(streaming.accumulated_text) :])
            else:
                streaming.accumulated_text = text
                streaming._count_text_mutation(1)
            _queue_delivery_request(
                delivery_queue,
                boundary_refresh=boundary_refresh,
                prior_delta_at=prior_delta_at,
                boundary_refresh_prior_delta_at=streaming.last_delta_at if boundary_refresh else None,
            )

        stream = ProgressStream(publish)
        ended_early = True
        try:
            yield stream
            ended_early = False
        finally:
            task_errors = await _stop_progress_tasks(
                delivery_queue,
                delivery_task,
                progress_task,
                pump,
                live_task=live_task,
                event_id=event_id,
                room_id=target.room_id,
            )
            stream.live_checkpoint = streaming.live.checkpoint() if streaming.live is not None else None
            _log_progress_task_errors(task_errors, event_id=event_id, room_id=target.room_id)
            if ended_early:
                await streaming.record_live_presentation()
