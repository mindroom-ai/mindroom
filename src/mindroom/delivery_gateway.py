"""Own visible Matrix delivery for already-generated responses."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from html import escape as html_escape
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, cast
from uuid import NAMESPACE_URL, uuid5
from weakref import WeakValueDictionary

import nio

from mindroom import constants, interactive
from mindroom import reply_lifecycle as rl
from mindroom.ai_run_metadata import build_terminal_note_ai_run_metadata_content, model_payload
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.cancellation import classify_cancel_source
from mindroom.constants import DURABLE_DELIVERY_ID_KEY, ROUTE_EVENT_TYPE, SKIP_MENTIONS_KEY
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.error_handling import with_error_fallback
from mindroom.event_journal import (
    MatrixDelivery,
    MatrixDeliveryView,
    ProjectedEvent,
    matrix_delivery_payload,
    replacement_target,
    thread_root,
)
from mindroom.event_journal.matrix_delivery import (
    DeliveryStage,
    MatrixDeliveryWorker,
    PermanentDeliveryError,
    RecoveryOutcome,
    ReplyRowDelivery,
    ReplyRowEnqueuer,
    SendDelivery,
)
from mindroom.event_journal.replies import (
    AppliedTransition,
    PreparedReplyRow,
    ReplyRowEnqueue,
    ReplyRowRequest,
)
from mindroom.failure_text import failure_text
from mindroom.final_delivery import (
    Cancelled,
    Completed,
    Failed,
    FailureCause,
    FinalDeliveryOutcome,
    Owed,
    StreamTransportOutcome,
    Suppressed,
    Suppression,
    hook_failure_reason,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import (
    DeliveredMatrixEvent,
    MatrixDeliveryFailure,
    MatrixDeliveryFailureKind,
    MatrixSendOutcome,
    build_edit_event_content,
    edit_message_outcome,
    resolve_room_encryption_outcome,
    send_frozen_outcome,
    send_message_outcome,
    send_room_event_result,
)
from mindroom.matrix.inline_media import attach_inline_media
from mindroom.matrix.large_messages import (
    MatrixEventTooLargeError,
    MatrixSidecarUploadError,
    fit_reasoning_to_ordinary_event,
    fit_silent_run_content,
    fits_one_event,
    prepare_large_message,
)
from mindroom.matrix.mentions import room_message_formatter
from mindroom.matrix.message_builder import build_message_content, build_reaction_content
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT, FrozenContent, TurnOutput, stamped
from mindroom.matrix.room_history_reads import (
    find_outbox_delivery_event_id_via_room_messages,
    find_route_event_id_via_room_messages,
    missing_outbox_delivery_copy_indices_via_room_messages,
)
from mindroom.matrix.segmented_messages import first_segment_target_bytes, segment_matrix_content
from mindroom.matrix.state_failures import is_transient_homeserver_status
from mindroom.message_target import MessageTarget
from mindroom.reply_lifecycle import Outcome as ReplyOutcome
from mindroom.reply_lifecycle import ProgressConfirmation as ReplyProgressConfirmation
from mindroom.reply_lifecycle import ReplyState
from mindroom.reply_presentation import (
    NoteKind,
    Presentation,
    RenderedReply,
    Segment,
    decode_presentation,
    note_segment,
    render,
    render_body,
    restart_note,
    with_trailing_note,
)
from mindroom.reply_scope import (
    ReplyWrite,
    ReplyWriteRefusedError,
    SpanHandle,
    approval_note_write,
    current_span,
    initial_write,
    interrupted_end,
    owed_note_write,
    release_decision,
    replaced_for_config_change,
    suppress_decision,
    terminal_source_decision,
    terminal_write,
)
from mindroom.requester_identity import is_access_checked_requester_id
from mindroom.response_lifecycle import answer_suppression
from mindroom.response_shutdown_diagnostics import ResponseShutdownPhase, response_shutdown_phase
from mindroom.runtime_protocols import SupportsClientConfig  # noqa: TC001
from mindroom.stop import send_stop_button
from mindroom.streaming import (
    USER_STOP_CANCEL_MSG,
    FinalTextTransform,
    ProgressPermission,
    ProgressState,
    StreamingResponse,
    copy_changed_tool_trace,
    current_task_is_process_shutdown,
    interactive_response_for_visible_body,
    is_error_ai_run,
    send_streaming_response,
    stream_progress_edits,
)
from mindroom.tool_system.events import build_tool_trace_content, tool_markers_in_text

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping, Sequence
    from contextlib import AbstractAsyncContextManager

    import structlog

    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.event_journal.replies import Decide, PostCommitEffect
    from mindroom.history.reply_compactions import ReplyCompactions
    from mindroom.history.types import (
        CompactionLifecycleFailure,
        CompactionLifecycleProgress,
        CompactionLifecycleStart,
        CompactionOutcome,
        PendingIdleCompaction,
    )
    from mindroom.hooks import MessageEnvelope, ResponseDraft
    from mindroom.matrix.provenance import OutboundProvenance
    from mindroom.response_lifecycle import ResponseHookService
    from mindroom.response_sources import ResponseSources
    from mindroom.streaming import (
        ProgressDelivered,
        ProgressEditPublisher,
        ProgressPublisher,
        ProgressWriteAhead,
        StreamInputChunk,
        TerminalEdit,
        TerminalSend,
    )
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.tool_system.events import StructuredStreamChunk, ToolTraceEntry
    from mindroom.turn_restrictions import TurnRestrictions

logger = get_logger(__name__)

_BEFORE_RESPONSE_HOOK_FAILURE_TEXT = "Response failed. Please retry."
_SEGMENT_PAYLOADS_RESULT_KEY = "io.mindroom.matrix_segment_payloads"


@dataclass(frozen=True, slots=True)
class _ReplyStreamHooks:
    """The callbacks that make a span's stream write its reply through the reply's records."""

    initial_send: TerminalSend
    terminal_send: TerminalSend
    terminal_edit: TerminalEdit
    progress_write_ahead: ProgressWriteAhead
    progress_delivered: ProgressDelivered


type _FailedDeliveries = frozenset[tuple[str, DeliveryStage]]


class _ResponseIntent(TypedDict):
    """Captured response content, before choosing its physical Matrix envelope."""

    content: dict[str, Any]
    new_text: NotRequired[str]
    continuation_reply_to_event_id: str | None


def _continuation_payloads(result: Mapping[str, object] | None) -> tuple[dict[str, Any], ...]:
    """Read the frozen continuation list from an outbox result, if present."""
    if result is None:
        return ()
    raw_payloads = result.get(_SEGMENT_PAYLOADS_RESULT_KEY, [])
    assert isinstance(raw_payloads, list), f"corrupt outbox result: {_SEGMENT_PAYLOADS_RESULT_KEY} is not a list"
    return tuple(dict(cast("dict[str, Any]", payload)) for payload in raw_payloads)


def _segment_transaction_id(base_transaction_id: str, index: int) -> str:
    """Derive a stable Matrix transaction ID for one continuation event."""
    return str(uuid5(NAMESPACE_URL, f"mindroom-matrix-segment:{base_transaction_id}:{index}"))


def _answer_owed(handle: SpanHandle | None) -> bool:
    """Return whether the span recorded its answer as its terminal row, which the outbox owns from then on."""
    return handle is not None and handle.span.outcome is rl.SpanOutcome.COMPLETED


def _refused_reply_outcome(
    refused: ReplyWriteRefusedError | None,
    request: FinalDeliveryRequest,
    tool_trace: Sequence[ToolTraceEntry] | None,
    extra_content: dict[str, Any] | None,
) -> FinalDeliveryOutcome:
    """Report an answer the reply's rules refused, or whose span already ended: a Stop to apply first, or a span that no longer owns it."""
    stopped = refused is not None and refused.transition.outcome is ReplyOutcome.RECOMPUTE
    return FinalDeliveryOutcome(
        ending=Cancelled("user_stop") if stopped else Failed(FailureCause.WRITE_REFUSED),
        event_id=request.existing_event_id,
        is_visible_response=request.existing_event_id is not None,
        tool_trace=tuple(tool_trace or ()),
        extra_content=extra_content,
    )


def _reply_body(
    text: str,
    tool_trace: list[ToolTraceEntry] | None,
    shown: Presentation | None,
) -> tuple[str, list[ToolTraceEntry] | None]:
    """Return the body and trace a reply write shows.

    Once a reply holds more than the writing span's answer, such as a resume
    below a replay's stopped attempt, only its whole presentation says that;
    the span's own text would replace what the reply already shows. A reply
    that hides tool calls sends no trace.
    """
    if shown is None or len(shown.segments) < 2:
        return text, tool_trace
    body, trace = render_body(shown)
    return body, (list(trace) or None) if shown.show_tool_calls else None


@asynccontextmanager
async def _whole_reply_progress(
    progress: AbstractAsyncContextManager[ProgressEditPublisher],
    handle: SpanHandle,
) -> AsyncIterator[ProgressPublisher]:
    """Publish each span update as a whole reply, with the owned presentation used to render it."""
    span_trace: list[ToolTraceEntry] = []
    async with progress as publish:

        async def publish_whole(chunk: StructuredStreamChunk) -> None:
            nonlocal span_trace
            # Producers can complete a tool in place or reuse the team's nested document state.
            span_trace = copy_changed_tool_trace(span_trace, chunk.tool_trace or ())
            shown = handle.presentation(chunk.content, tuple(span_trace), team_state=deepcopy(chunk.presentation_state))
            body, trace = render_body(shown)
            await publish(replace(chunk, content=body, tool_trace=list(trace)), provenance=shown)

        yield publish_whole


def _unfinished_stream_outcome(
    request: FinalizeStreamedResponseRequest,
    ending: Cancelled | Failed,
) -> FinalDeliveryOutcome:
    """Report a streamed reply whose finalization a cancellation or failure cut short, with the event that stays.

    That is the event the stream showed, or else an earlier answer the reply writes over.
    """
    stream_outcome = request.stream_transport_outcome
    event_id = stream_outcome.visible_event_id
    if event_id is None and request.existing_event_id is not None and not request.existing_event_is_placeholder:
        event_id = request.existing_event_id
    return FinalDeliveryOutcome(
        ending=ending,
        event_id=event_id,
        is_visible_response=event_id is not None,
        final_visible_body=stream_outcome.visible_body_text if stream_outcome.visible_event_id is not None else None,
        tool_trace=tuple(request.tool_trace or ()),
        extra_content=request.extra_content,
    )


def _with_note(shown: Presentation, note: Segment) -> Presentation:
    """Return what a reply shows with one note: below its content, or instead of content Matrix refused."""
    if note.note is NoteKind.DELIVERY_FAILED:
        # Matrix refused this content for good, so the note cannot carry it.
        return with_trailing_note(replace(shown, segments=()), note)
    return with_trailing_note(shown, note)


def _is_model_switch(saved_model: object, live_model: Mapping[str, str]) -> bool:
    """Return whether ``live_model`` switches away from ``saved_model``'s configured model."""
    if not isinstance(saved_model, Mapping):
        return False
    saved_config = saved_model.get("config")
    live_config = live_model.get("config")
    if saved_config is not None and live_config is not None:
        return saved_config != live_config
    if saved_config is None:
        return saved_model.get("id") != live_model.get("id")
    return False


def _resolve_provisional_ai_run(
    handle: SpanHandle | None,
    *,
    live_model: Mapping[str, str] | None,
    fallback_model: Mapping[str, str] | None,
    shown_ai_run: Mapping[str, Any] | None,
    provisional: Mapping[str, Any] | None = None,
) -> Mapping[str, Any] | None:
    """Resolve provisional ``ai_run`` metrics from a live span handle, explicit override, or ``Presentation.ai_run``."""
    if handle is not None and handle.ai_run_progress.has_metrics():
        return handle.ai_run_progress.payload(fallback_model=fallback_model)
    if provisional is not None:
        return provisional
    if shown_ai_run is not None:
        if live_model is not None and _is_model_switch(shown_ai_run.get("model"), live_model):
            return {
                **{key: value for key, value in shown_ai_run.items() if key not in ("context", "tools")},
                "model": dict(live_model),
            }
        return shown_ai_run
    if handle is not None:
        return handle.ai_run_progress.payload(fallback_model=fallback_model)
    return None


def _ensure_terminal_ai_run_metadata(
    extra_content: dict[str, Any],
    *,
    reply_model: Mapping[str, str] | None,
    provisional: Mapping[str, Any] | None = None,
    edited_existing: bool,
    required: bool = False,
) -> None:
    """Guarantee that a finalized write never leaves ``io.mindroom.ai_run`` status-less or drops an earlier one."""
    ai_run = extra_content.get(constants.AI_RUN_METADATA_KEY)
    if isinstance(ai_run, dict) and "status" not in ai_run:
        updated_ai_run = dict(ai_run)
        if "model" not in updated_ai_run and reply_model is not None:
            updated_ai_run["model"] = dict(reply_model)
        updated_ai_run["status"] = constants.STREAM_STATUS_COMPLETED
        extra_content[constants.AI_RUN_METADATA_KEY] = updated_ai_run
    elif (edited_existing or required) and constants.AI_RUN_METADATA_KEY not in extra_content:
        extra_content.update(
            build_terminal_note_ai_run_metadata_content(
                "completed",
                model=None if provisional is not None and "model" in provisional else reply_model,
                provisional=provisional,
            ),
        )


type _SilentRunSnapshot = tuple[tuple[ToolTraceEntry, ...], dict[str, Any]]


def _capture_silent_run(request: FinalDeliveryRequest, handle: SpanHandle) -> _SilentRunSnapshot:
    """Capture data for the audit only, before a hook can change or suppress its presentation."""
    handle.silent_schedule = request.identity.silent_schedule
    if handle.silent_schedule is None:
        return (), {}
    trace = deepcopy(tuple(request.tool_trace or ()) + request.hidden_tool_trace)
    ai_run = (request.extra_content or {}).get(constants.AI_RUN_METADATA_KEY)
    return trace, {constants.AI_RUN_METADATA_KEY: deepcopy(ai_run)} if isinstance(ai_run, dict) else {}


async def _silent_run_trace(handle: SpanHandle, captured: tuple[ToolTraceEntry, ...]) -> dict[str, object]:
    """Use every journaled execution, plus presentation entries without a corresponding journal row."""
    durable = await handle.runtime.reply_tool_calls(handle.reply_id)
    known = {(entry.tool_name, entry.tool_call_id) for entry in durable if entry.tool_call_id is not None}
    trace = list(durable)
    for entry in (*render_body(handle.base)[1], *captured):
        if entry.tool_call_id is not None:
            key = (entry.tool_name, entry.tool_call_id)
            if key in known:
                continue
            known.add(key)
        elif entry in trace:
            continue
        trace.append(entry)
    return build_tool_trace_content(trace) or {}


@dataclass(frozen=True)
class _NoteRow:
    """One note row composed from its reply as the reply stands: the write, how it renders, and where it goes."""

    reply: rl.Reply
    write: ReplyWrite
    rendered: RenderedReply
    target: MessageTarget
    model: Mapping[str, str] | None = None
    error_info: Mapping[str, Any] | None = None
    provisional: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class _SentNote:
    """A note row the reply's rule took or refused."""

    row: _NoteRow
    # The reply's event the row shows on; ``None`` when its delivery failed or the rule wrote no row.
    event_id: str | None
    refused: bool


def _shown_before(reply: rl.Reply, handle: SpanHandle | None) -> Presentation:
    """Return what the reply may show now, as its latest write recorded it."""
    stored = reply.possibly_shown if reply.possibly_shown is not None else reply.presentation
    shown = decode_presentation(stored)
    if handle is not None:
        shown = replace(
            shown.with_turn_restrictions(handle.base.turn_restrictions),
            placeholder=handle.base.placeholder,
            show_tool_calls=handle.base.show_tool_calls,
        )
    return shown


def _reply_row_wire_content(claimed: MatrixDelivery) -> dict[str, Any]:
    """Reproduce the envelope of a claimed, pre-upgrade wrapperless reply edit.

    An attempted legacy row must match the physical event it sent, including
    its outer HTML fallback for plain text. New intents freeze the full edit
    envelope before claim and never take this compatibility path.
    """
    assert claimed.payload is not None, "a claimed delivery has a wire payload"
    payload = dict(claimed.payload)
    if claimed.reply_id is None or claimed.edits_event_id is None or "m.new_content" in payload:
        return payload
    stored_text = None if claimed.reply_row is None else claimed.reply_row.new_text
    new_text = stored_text if stored_text is not None else str(payload.get("body", ""))
    envelope = build_edit_event_content(event_id=claimed.edits_event_id, new_content=payload, new_text=new_text)
    envelope.update(format="org.matrix.custom.html", formatted_body=payload.get("formatted_body", new_text))
    envelope[DURABLE_DELIVERY_ID_KEY] = payload.get(DURABLE_DELIVERY_ID_KEY)
    return envelope


class _DeliveryRefusedError(RuntimeError):
    """Matrix declined one outbox delivery, leaving it unacknowledged."""

    def __init__(self, message: str, *, failure: MatrixDeliveryFailure | None = None) -> None:
        super().__init__(message)
        self.failure = failure


class _DeliveryObservationError(RuntimeError):
    """Matrix did not provide authoritative metadata for a delivered event."""


@dataclass(frozen=True)
class ResponseIdentity:
    """Identify which visible response a delivery or hook call belongs to."""

    response_kind: str
    response_envelope: MessageEnvelope
    correlation_id: str
    # The ID the turn's hooks carry as ``ctx.turn_id``; delivery keys the response by its envelope's source event.
    turn_id: str
    sources: ResponseSources
    participating_agent_names: tuple[str, ...] = ()
    # Set for a contact turn, whose answer is never shown.
    contact_turn: bool = False
    silent_schedule: dict[str, str] | None = None


@dataclass(frozen=True)
class SendTextRequest:  # noqa: D101
    target: MessageTarget
    response_text: str
    provenance: OutboundProvenance = field(kw_only=True)
    skip_mentions: bool = False
    tool_trace: list[ToolTraceEntry] | None = None
    extra_content: dict[str, Any] | None = None
    # The turn this send belongs to, when it belongs to one. Present, the send
    # goes through the outbox and carries a transaction ID derived from this
    # value, so a resend after a crash collapses onto the event the homeserver
    # already accepted. Absent, the send is not a turn -- a voice echo, a
    # command confirmation -- and takes the direct path, because a synthetic
    # turn ID would put a row in the outbox that recovery cannot reason about.
    delivery_turn_id: str | None = None
    # The Matrix transaction of a send that is not a turn's, so its retry collapses onto the event already accepted.
    transaction_id: str | None = None
    # The stored turn the producer recorded this answer for; its FINAL binds that turn and settles its sources.
    delivery_turn_key: str | None = None
    delivery_result: dict[str, object] | None = None
    # Set when this send is a durable write of an agent or team reply.
    reply_write: ReplyWrite | None = None
    failed_deliveries: _FailedDeliveries | None = None


@dataclass(frozen=True)
class EditTextRequest:  # noqa: D101
    target: MessageTarget
    event_id: str
    new_text: str
    provenance: OutboundProvenance = field(kw_only=True)
    tool_trace: list[ToolTraceEntry] | None = None
    extra_content: dict[str, Any] | None = None
    delivery_result: dict[str, object] | None = None
    # Set when this edit is a durable write of an agent or team reply.
    reply_write: ReplyWrite | None = None
    failed_deliveries: _FailedDeliveries | None = None


@dataclass(frozen=True)
class FinalDeliveryRequest:  # noqa: D101
    target: MessageTarget
    existing_event_id: str | None
    response_text: str
    identity: ResponseIdentity
    tool_trace: list[ToolTraceEntry] | None
    extra_content: dict[str, Any] | None
    skip_mentions: bool = False
    hidden_tool_trace: tuple[ToolTraceEntry, ...] = ()


@dataclass(frozen=True)
class MatrixCompactionLifecycle:
    """Matrix-backed compaction lifecycle notice adapter."""

    delivery_gateway: DeliveryGateway
    target: MessageTarget
    reply_to_event_id: str | None

    def record_idle(self, pending: PendingIdleCompaction, on_delivered: Callable[[], Awaitable[None]]) -> bool:  # noqa: ARG002
        """Leave idle compactions for a reply rather than sending a separate notice."""
        return False

    async def start(self, event: CompactionLifecycleStart) -> str | None:
        """Send the initial visible lifecycle notice."""
        return await self.delivery_gateway._send_compaction_lifecycle_start(
            target=self.target,
            reply_to_event_id=self.reply_to_event_id,
            event=event,
        )

    async def progress(self, event: CompactionLifecycleProgress) -> None:
        """Edit the lifecycle notice after persisted compaction progress."""
        await self.delivery_gateway._edit_compaction_lifecycle_progress(
            target=self.target,
            event=event,
        )

    async def complete_success(self, outcome: CompactionOutcome) -> None:
        """Edit the lifecycle notice after successful compaction."""
        await self.delivery_gateway._edit_compaction_lifecycle_success(
            target=self.target,
            outcome=outcome,
        )

    async def complete_failure(self, event: CompactionLifecycleFailure) -> None:
        """Edit the lifecycle notice after failed compaction."""
        await self.delivery_gateway._edit_compaction_lifecycle_failure(
            target=self.target,
            event=event,
        )


@dataclass(frozen=True)
class StreamingDeliveryRequest:
    """Parameters for streamed Matrix delivery."""

    target: MessageTarget
    response_stream: AsyncIterator[StreamInputChunk]
    # The visible response this stream is. Required, because every stream is
    # some turn's answer. The gateway reads from it the causing event, which
    # gates the stream's edits on that turn's membership and names the
    # interactive source; the requester the reply acts for; and the final-answer
    # transform, which shapes the text before the terminal payload is frozen
    # rather than as a second edit after it was delivered. The span's sources,
    # not this identity, name the reply's rows.
    identity: ResponseIdentity
    existing_event_id: str | None = None
    adopt_existing_placeholder: bool = False
    show_tool_calls: bool = False
    extra_content: MutableMapping[str, Any] | None = None
    tool_trace_collector: list[ToolTraceEntry] | None = None
    # The automatic compactions the reply runs, which its writes carry.
    compactions: ReplyCompactions | None = None
    streaming_cls: type[StreamingResponse] = StreamingResponse
    pipeline_timing: DispatchPipelineTiming | None = None
    visible_event_id_callback: Callable[[str], None] | None = None
    visible_progress_callback: Callable[[str, Sequence[ToolTraceEntry]], None] | None = None
    pending_mid_turn_callback: Callable[[], tuple[dict[str, str], ...]] | None = None
    allow_new_terminal_message: Callable[[], bool] | None = None
    placeholder_ready: Callable[[], Awaitable[bool]] | None = None
    resolved_in_turn: Callable[[], bool] | None = None


@dataclass(frozen=True)
class DeliveryGatewayDeps:
    """Explicit dependencies needed for Matrix delivery."""

    runtime: SupportsClientConfig
    runtime_paths: RuntimePaths
    agent_name: str
    logger: structlog.stdlib.BoundLogger
    resolver: ConversationResolver
    response_hooks: ResponseHookService
    outbox: MatrixDeliveryView
    # The outbox-enqueue handoff: the journal owns an actionable source until the
    # turn's answer is durably owed to a room, and this is where that becomes
    # true. Everything after it is the outbox's to recover. Told the sources the
    # outbox took over, after their commit.
    turn_handoff: Callable[[tuple[str, ...]], None]
    # The Matrix device this process sends as, asked for rather than held: the
    # gateway is built before login, and a re-login replaces it. ``None`` means
    # no login has completed, which the outbox reads as "device unknown".
    sending_device_id: Callable[[], str | None] = lambda: None
    # Runs what committed reply transitions left for after their commit:
    # cancelling a span a Stop reached, waking an approval source.
    reply_effects: Callable[[tuple[PostCommitEffect, ...]], Awaitable[None]] | None = None
    # Wakes claims that waited for a reply's earlier writes.
    reply_row_resolved: Callable[[str], None] | None = None
    # Whether a finalized reply should suppress push notifications.
    should_suppress_final_push: Callable[[MessageTarget, ResponseIdentity], Awaitable[bool]] | None = None


_MATRIX_DELIVERY_FAILURE_REASONS: dict[MatrixDeliveryFailureKind, str] = {
    MatrixDeliveryFailureKind.ENCRYPTION_GUARD: "encrypted delivery rejected by local trust policy",
    MatrixDeliveryFailureKind.UNKNOWN_ENCRYPTION_STATE: "room encryption state unknown",
    MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE: "matrix event exceeds the hard size limit",
    MatrixDeliveryFailureKind.ENCRYPTION_REFUSED: "homeserver refuses encrypted events",
    MatrixDeliveryFailureKind.SEND_EXCEPTION: "matrix delivery raised a local exception",
    MatrixDeliveryFailureKind.UNEXPECTED_RESPONSE: "matrix delivery returned an unexpected response",
}
# Refusals no resend can change: the outbox records them as permanent failures instead of retrying.
_PERMANENT_MATRIX_DELIVERY_FAILURES = frozenset(
    {MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, MatrixDeliveryFailureKind.ENCRYPTION_REFUSED},
)


def _matrix_delivery_failure_reason(outcome: MatrixSendOutcome) -> str:
    """Translate one typed Matrix delivery failure into the gateway failure vocabulary."""
    if isinstance(outcome, MatrixDeliveryFailure):
        return f"{_MATRIX_DELIVERY_FAILURE_REASONS[outcome.kind]}: {outcome.detail}"
    return "matrix delivery failed"


@dataclass(frozen=True)
class FinalizeStreamedResponseRequest:
    """Parameters for finalizing one streamed Matrix response."""

    target: MessageTarget
    stream_transport_outcome: StreamTransportOutcome
    initial_delivery_kind: Literal["sent", "edited"]
    identity: ResponseIdentity
    tool_trace: list[ToolTraceEntry] | None
    extra_content: dict[str, Any] | None
    existing_event_id: str | None = None
    existing_event_is_placeholder: bool = False


@dataclass(frozen=True)
class DeliveryGateway:
    """Send, edit, redact, and finalize visible Matrix responses."""

    deps: DeliveryGatewayDeps
    _delivery_turn_locks: WeakValueDictionary[str, asyncio.Lock] = field(
        default_factory=WeakValueDictionary,
        init=False,
        repr=False,
        compare=False,
    )
    _reply_debt_locks: WeakValueDictionary[str, asyncio.Lock] = field(
        default_factory=WeakValueDictionary,
        init=False,
        repr=False,
        compare=False,
    )

    def _ready_client(self) -> nio.AsyncClient:
        """Return the current Matrix client required for delivery."""
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for response delivery"
            raise RuntimeError(msg)
        return client

    async def send_judgment_reaction(
        self,
        *,
        turn_id: str,
        room_id: str,
        event_id: str,
        key: str,
        kind: Literal["participation_decline", "mid_turn_defer", "approval_wait", "contact_turn"],
    ) -> None:
        """Best-effort acknowledgement of a deliberate judgment on the turn ``turn_id``, stable across replays."""
        # A reaction is direct transport, outside the outbox's durable refusal, so it checks the turn's membership itself.
        if not await self.deps.outbox.turn_membership_is_current(turn_id=turn_id, room_id=room_id):
            return
        client = self._ready_client()
        # Exclude the emoji so a config reload cannot duplicate a replayed reaction.
        transaction_id = str(
            uuid5(NAMESPACE_URL, json.dumps([f"mindroom-{kind.replace('_', '-')}", client.user_id, room_id, event_id])),
        )
        result = await send_room_event_result(
            client,
            room_id,
            "m.reaction",
            build_reaction_content(event_id, key),
            provenance=UNRESTRICTED_OUTPUT,
            transaction_id=transaction_id,
            operation=f"{kind}_reaction",
        )
        if not isinstance(result, nio.RoomSendResponse):
            self.deps.logger.warning("Judgment reaction failed", kind=kind, room_id=room_id, event_id=event_id)

    async def _acknowledged_delivery(
        self,
        turn_id: str,
        stage: DeliveryStage,
        event_id: str,
        fallback: dict[str, Any],
    ) -> DeliveredMatrixEvent:
        """Return what was actually delivered for an already-acknowledged row.

        The payload comes from the row, not from this caller. A rerun turn can
        arrive with regenerated text, and reporting that as what is in the room
        would tell every downstream consumer that the event says something it
        does not -- under the event ID of the message that really was sent.
        """
        row = await self.deps.outbox.load_matrix_delivery(delivery_id=turn_id, stage=stage)
        if row is None:
            return DeliveredMatrixEvent(event_id=event_id, content_sent=fallback)
        assert row.payload is not None, "an acknowledged delivery has a wire payload"
        content = dict(row.payload)
        return DeliveredMatrixEvent(event_id=event_id, content_sent=content)

    async def _send_claimed(
        self,
        claimed: MatrixDelivery,
    ) -> DeliveredMatrixEvent:
        """Send one claimed delivery exactly as it was frozen, continuations included.

        The payload is the stored envelope, not something rebuilt from the
        request, and the transaction ID is the one the row already holds. A
        retry that rebuilt either would let the homeserver accept the resend
        as a new event instead of collapsing it onto the earlier one, mint a
        duplicate, and leave the durable result and the room disagreeing
        forever. Continuations get deterministic transaction IDs derived from
        the row's, so their retries collapse the same way.
        """
        outcome = await self._send_frozen(
            claimed,
            _reply_row_wire_content(claimed),
            transaction_id=claimed.transaction_id,
            what="delivery",
            operation="edit_message" if claimed.edits_event_id is not None else "send_message",
        )
        for index, continuation in enumerate(_continuation_payloads(claimed.result), start=1):
            await self._send_frozen(
                claimed,
                continuation,
                transaction_id=_segment_transaction_id(claimed.transaction_id, index),
                what=f"continuation {index}",
            )
        return outcome

    async def _send_claimed_event(self, claimed: MatrixDelivery) -> str:
        """Send one claimed delivery and return the event Matrix accepted."""
        return (await self._send_claimed(claimed)).event_id

    async def _send_frozen(
        self,
        claimed: MatrixDelivery,
        content: dict[str, Any],
        *,
        transaction_id: str,
        what: str,
        operation: str = "send_message",
    ) -> DeliveredMatrixEvent:
        """Send one frozen event of a claimed delivery, mapping refusals to exceptions."""
        outcome = await send_frozen_outcome(
            self._ready_client(),
            claimed.room_id,
            FrozenContent(content),
            operation=operation,
            message_type=claimed.event_type,
            transaction_id=transaction_id,
            transient_failure_recoverable=True,
        )
        if isinstance(outcome, MatrixDeliveryFailure):
            detail = _matrix_delivery_failure_reason(outcome)
            if outcome.kind in _PERMANENT_MATRIX_DELIVERY_FAILURES:
                raise PermanentDeliveryError(detail)
            msg = f"Matrix refused {what} for turn {claimed.delivery_id!r} stage {claimed.stage.value!r}: {detail}"
            raise _DeliveryRefusedError(msg, failure=outcome)
        return outcome

    async def _observe_matrix_event(
        self,
        *,
        room_id: str,
        event_id: str,
    ) -> ProjectedEvent | None:
        """Read one event's authoritative ordering metadata from Matrix."""
        client = self._ready_client()
        response = await client.room_get_event(room_id, event_id)
        if not isinstance(response, nio.RoomGetEventResponse):
            msg = f"Matrix could not read delivered event {event_id!r} in {room_id!r}"
            raise _DeliveryObservationError(msg)
        event = response.event
        if isinstance(event, nio.MegolmEvent):
            msg = f"Matrix could not decrypt delivered event {event_id!r} in {room_id!r}"
            raise _DeliveryObservationError(msg)
        if event.event_id != event_id or event.sender != client.user_id:
            msg = f"Matrix returned the wrong delivered event for {event_id!r}"
            raise _DeliveryObservationError(msg)
        source = event.source
        source_room_id = source.get("room_id") if isinstance(source, dict) else None
        if source_room_id is not None and source_room_id != room_id:
            msg = f"Matrix returned delivered event {event_id!r} from the wrong room"
            raise _DeliveryObservationError(msg)
        timestamp = event.server_timestamp
        if not isinstance(timestamp, int) or isinstance(timestamp, bool):
            msg = f"Matrix returned delivered event {event_id!r} without a server timestamp"
            raise _DeliveryObservationError(msg)
        unsigned = source.get("unsigned") if isinstance(source, dict) else None
        if isinstance(unsigned, dict) and "redacted_because" in unsigned:
            return None
        content = source.get("content") if isinstance(source, dict) else None
        if not isinstance(content, dict):
            msg = f"Matrix returned delivered event {event_id!r} without content"
            raise _DeliveryObservationError(msg)
        # This account sent the event, and the projection holds its replies with their tool markers in their text.
        content = tool_markers_in_text(content)
        return ProjectedEvent(
            event_id=event_id,
            room_id=room_id,
            thread_id=thread_root(content),
            sender=event.sender,
            origin_server_ts=timestamp,
            transaction_id=event.transaction_id if isinstance(event.transaction_id, str) else None,
            content=content,
            replaces_event_id=replacement_target(content),
            redacts_event_id=None,
        )

    async def _observe_delivered(self, claimed: MatrixDelivery, event_id: str) -> tuple[ProjectedEvent, ...]:
        """Return the target and result one delivered outbox row made visible."""
        if claimed.edits_event_id is None and not claimed.has_interactive_prompt:
            return ()
        projections: list[ProjectedEvent] = []
        if claimed.edits_event_id is not None:
            target = await self._observe_matrix_event(
                room_id=claimed.room_id,
                event_id=claimed.edits_event_id,
            )
            if target is None:
                return ()
            projections.append(target)
        delivered = await self._observe_matrix_event(
            room_id=claimed.room_id,
            event_id=event_id,
        )
        if delivered is None:
            return ()
        projections.append(delivered)
        return tuple(projections)

    def _response_delivery(
        self,
        send: SendDelivery,
        *,
        handoff: Callable[[tuple[str, ...]], None] | None,
        on_preparation_failure: Callable[[MatrixDeliveryFailure], None] | None = None,
    ) -> MatrixDeliveryWorker:
        """Return the outbox writer, for a live delivery or for recovery.

        Both go through here so they cannot drift. They did: recovery was built
        separately and silently lacked turn completion, so a recovered
        answer acknowledged its row while the turn record stayed ignorant of
        the event -- the very state the deleted repair pass used to fix.

        The handoff is the one real difference, and recovery passes ``None``:
        it resends rows that already exist, and the sources those rows answer
        were handed over when the rows were first recorded.
        """
        return MatrixDeliveryWorker(
            store=self.deps.outbox,
            send=send,
            observe_delivered=self._observe_delivered,
            event_type="m.room.message",
            sending_device_id=self.deps.sending_device_id(),
            resolve_delivered=self._delivered_under_a_previous_device,
            handoff=handoff,
            completes_turns=True,
            process_shutdown_requested=current_task_is_process_shutdown,
            delivery_locks=self._delivery_turn_locks,
            reply_row_resolved=self.deps.reply_row_resolved,
            run_reply_effects=self._run_reply_effects,
            prepare_before_claim=partial(self._prepare_unattempted_delivery, on_failure=on_preparation_failure),
        )

    def _recovery_worker(self) -> MatrixDeliveryWorker:
        """Use the same writer and exact locks for recovery and normal delivery."""
        return self._response_delivery(self._send_claimed_event, handoff=None)

    def _silent_run_worker(self) -> MatrixDeliveryWorker:
        """Audit rows use the same outbox but do not project or complete a visible response."""
        return replace(
            self._recovery_worker(),
            event_type=constants.SILENT_SCHEDULE_RUN_EVENT_TYPE,
            completes_turns=False,
            observe_delivered=None,
        )

    async def _delivered_under_a_previous_device(self, claimed: MatrixDelivery) -> str | None:
        """Return the exact marker-bearing event an earlier device delivered."""
        client = self._ready_client()
        response_sender = client.user_id
        if not response_sender:
            return None
        event_id = await find_outbox_delivery_event_id_via_room_messages(
            client,
            claimed.room_id,
            delivery_sender=response_sender,
            source_event_ids=(),
            # What the row sent, including the edit envelope a late-bound reply edit gets when claimed.
            delivery_content=_reply_row_wire_content(claimed),
            delivery_event_type=claimed.event_type,
        )
        if event_id is not None:
            await self._deliver_missing_continuations(claimed)
        return event_id

    async def _deliver_missing_continuations(self, claimed: MatrixDelivery) -> None:
        """Send the continuation events an earlier device never got into the room.

        Adopting a segmented delivery keys on the primary event alone, so a
        crash between the primary and its continuations would acknowledge the
        row with most of the answer never sent. Reconciliation counts copies
        rather than checking existence: long homogeneous responses can repeat
        a byte-identical continuation payload, and one observed event must not
        satisfy several positions. Found copies are consumed as credits across
        the expected positions, so exactly the missing ones are sent -- a
        blind resend from this device would duplicate them, because
        transaction IDs are scoped to the device that used them. A failed
        lookup or send raises, leaving the row unacknowledged so the next
        recovery pass resumes exactly here.
        """
        continuations = _continuation_payloads(claimed.result)
        if not continuations:
            return
        client = self._ready_client()
        response_sender = client.user_id
        assert response_sender, "continuation reconciliation requires a logged-in client"
        missing_indices = await missing_outbox_delivery_copy_indices_via_room_messages(
            client,
            claimed.room_id,
            delivery_sender=response_sender,
            delivery_contents=continuations,
            delivery_event_type=claimed.event_type,
        )
        for index in missing_indices:
            await self._send_frozen(
                claimed,
                continuations[index],
                transaction_id=_segment_transaction_id(claimed.transaction_id, index + 1),
                what=f"continuation {index + 1}",
            )
        if missing_indices:
            self.deps.logger.info(
                "Recovered segmented Matrix response continuations",
                delivery_id=claimed.delivery_id,
                stage=claimed.stage.value,
                continuation_count=len(missing_indices),
            )

    async def recover_deliveries(self) -> RecoveryOutcome:
        """Resend every delivery whose Matrix outcome this process cannot know.

        A delivery the homeserver already accepted is resent under the same
        transaction ID and collapses back onto the same event, so recovery
        cannot duplicate a visible answer -- which is what makes resending
        unconditionally the safe choice over trying to work out what happened.
        That holds for as long as the device holding the transaction ID's
        namespace is the one retrying, so this pass carries the current device
        and the room lookup that covers the case where it is not.

        A send that fails again leaves its row unacknowledged and is counted in
        the returned outcome, which is how the caller knows to come back.
        Nothing escapes here.
        """
        outcome = await self._recovery_worker().recover()
        audit = await self._silent_run_worker().recover()
        # Debt a crash or an earlier failure left: notes owed, events to redact.
        unsettled_debt = 0
        for reply in await self.deps.outbox.replies.with_pending_work():
            if not await self.settle_reply_debt(reply.reply_id, failed_deliveries=outcome.failed_deliveries):
                unsettled_debt += 1
        return replace(
            outcome,
            recovered=outcome.recovered + audit.recovered,
            failed=outcome.failed + audit.failed + unsettled_debt,
            failed_deliveries=outcome.failed_deliveries | audit.failed_deliveries,
        )

    async def _frozen_delivery(self, delivery_id: str, stage: DeliveryStage) -> MatrixDelivery | None:
        """Find a retry that no longer needs admission or preparation as a new response."""
        row = await self.deps.outbox.load_matrix_delivery(delivery_id=delivery_id, stage=stage)
        return row if row is not None and (row.attempted or row.acknowledged_event_id is not None) else None

    async def _frozen_reply_payload(self, write: ReplyWrite) -> Mapping[str, object] | None:
        """Recognize the same reused rows as the transactional reply decision."""
        if write.stage not in {DeliveryStage.INITIAL, DeliveryStage.FINAL}:
            return None  # EDITs are sequenced writes, not the reusable INITIAL/FINAL slots.
        row = await self._frozen_delivery(write.span.delivery_id, write.stage)
        if row is None or row.reply_id is None:
            return None
        if write.create is not None:
            # An interactive acknowledgement can reuse the reply created by its first write.
            return row.payload
        if row.reply_id != write.reply_id or (write.stage is DeliveryStage.FINAL and row.span_id != write.span.span_id):
            return None
        return row.payload

    async def _send_content(  # noqa: PLR0911
        self,
        request: SendTextRequest,
        room_id: str,
        content: dict[str, Any],
    ) -> MatrixSendOutcome | None:
        """Send one built message, through the outbox when it belongs to a turn.

        A send with no turn behind it -- a voice echo, a command confirmation,
        a reconciliation notice -- takes the direct path. It has no identity
        that survives a restart, so there is nothing for recovery to key on and
        a durable row would only be a row nobody can resolve.
        """
        client = self._ready_client()
        if request.reply_write is not None:
            return await self._deliver_reply_write(
                request.reply_write,
                target=request.target,
                content=content,
                provenance=request.provenance,
                new_text=None,
                result=request.delivery_result,
                failed_deliveries=request.failed_deliveries,
            )
        if request.delivery_turn_id is None:
            return await send_message_outcome(
                client,
                room_id,
                content,
                provenance=request.provenance,
                transaction_id=request.transaction_id,
            )
        requested_delivery: DeliveredMatrixEvent | None = None

        async def send(claimed: MatrixDelivery) -> str:
            nonlocal requested_delivery
            delivered = await self._send_claimed(claimed)
            if claimed.stage is DeliveryStage.FINAL:
                requested_delivery = delivered
            return delivered.event_id

        existing = await self._frozen_delivery(request.delivery_turn_id, DeliveryStage.FINAL)
        payload = None if existing is None else existing.payload
        intent = None
        if payload is None:
            intent = await self._capture_response_intent(request.target, content, provenance=request.provenance)
            if isinstance(intent, MatrixDeliveryFailure):
                return intent
        preparation_failures: list[MatrixDeliveryFailure] = []
        try:
            event_id = await self._response_delivery(
                send,
                handoff=self.deps.turn_handoff,
                on_preparation_failure=preparation_failures.append,
            ).deliver(
                delivery_id=request.delivery_turn_id,
                stage=DeliveryStage.FINAL,
                room_id=room_id,
                thread_id=request.target.resolved_thread_id,
                payload=payload,
                response_intent=intent,
                result=request.delivery_result,
                turn_key=request.delivery_turn_key,
            )
        except _DeliveryRefusedError as exc:
            return exc.failure
        if event_id is None:
            return preparation_failures[-1] if preparation_failures else None
        if requested_delivery is not None and requested_delivery.event_id == event_id:
            return requested_delivery
        # The delivery was already acknowledged, so nothing was sent and the
        # callback never ran. That is a turn re-running after its answer
        # reached the room; reporting it as a failed send would make a
        # delivered answer look lost and invite a duplicate.
        return await self._acknowledged_delivery(request.delivery_turn_id, DeliveryStage.FINAL, event_id, content)

    async def _capture_reply_row(
        self,
        write: ReplyWrite,
        target: MessageTarget,
        content: dict[str, Any],
        new_text: str | None,
        result: dict[str, object] | None,
        *,
        provenance: OutboundProvenance,
    ) -> PreparedReplyRow | MatrixDeliveryFailure:
        """Only a new reply write requires admission and a response intent."""
        payload = await self._frozen_reply_payload(write)
        if payload is not None:
            return PreparedReplyRow(payload=payload, result=result)
        # Presentation owns the history's denials; a producer may only add to them.
        reply_provenance = TurnOutput(
            write.shown.with_turn_restrictions(provenance.restrictions).turn_restrictions,
            acting_requester=provenance.acting_requester if isinstance(provenance, TurnOutput) else None,
        )
        intent = await self._capture_response_intent(
            target,
            content,
            provenance=reply_provenance,
            new_text=None if write.stage is DeliveryStage.INITIAL else new_text,
        )
        return (
            intent
            if isinstance(intent, MatrixDeliveryFailure)
            else PreparedReplyRow(response_intent=intent, result=result)
        )

    async def _deliver_reply_write(  # noqa: C901
        self,
        write: ReplyWrite,
        *,
        target: MessageTarget,
        content: dict[str, Any],
        provenance: OutboundProvenance,
        new_text: str | None,
        result: dict[str, object] | None,
        failed_deliveries: _FailedDeliveries | None = None,
    ) -> MatrixSendOutcome | None:
        """Send one durable write of a reply as its next row, after the reply's earlier rows.

        The lifecycle rule decides the row and its target inside the enqueue transaction.
        An earlier create may still have to bind the target before the edit can be
        prepared. A rule that writes no row raises ``ReplyWriteRefusedError``.
        The returned event is the one the reply shows on.
        """
        handle = write.handle
        schedule = handle.silent_schedule if handle is not None else write.silent_schedule
        if schedule is not None and not write.placeholder_only:
            content[constants.SILENT_SCHEDULE_RUN_CONTENT_KEY] = {"version": 1, **schedule}
        prepared = await self._capture_reply_row(write, target, content, new_text, result, provenance=provenance)
        if isinstance(prepared, MatrixDeliveryFailure):
            return prepared
        preparation_failures: list[MatrixDeliveryFailure] = []
        recorded: list[ReplyRowEnqueue] = []
        refused_failure: MatrixDeliveryFailure | None = None

        def enqueued(row: ReplyRowEnqueue) -> None:
            # Before any send can fail, so a retry knows the span moved on.
            recorded.append(row)
            if write.handle is not None:
                write.handle.note(row.applied)

        try:
            delivery = await self._response_delivery(
                self._send_claimed_event,
                handoff=self.deps.turn_handoff,
                on_preparation_failure=preparation_failures.append,
            ).deliver_reply_row(
                ReplyRowRequest(
                    reply_id=write.reply_id,
                    span_id=write.span.span_id,
                    decide=write.decide,
                    placeholder_only=write.placeholder_only,
                    create=write.create,
                    stage=write.stage,
                    author_generation=None if write.handle is None else write.handle.runtime.generation,
                ),
                prepared,
                enqueue=write.enqueue,
                on_enqueued=enqueued,
                failed_deliveries=failed_deliveries,
            )
        except _DeliveryRefusedError as exc:
            # Refused before or while sending: what was recorded still ran its transaction.
            refused_failure = exc.failure
            delivery = ReplyRowDelivery(enqueue=recorded[0] if recorded else None)
        finally:
            # Once the outbox owns the entry, a later reply must not repeat it, even if Matrix is down.
            if (
                write.handle is not None
                and not write.placeholder_only
                and write.handle.compactions.has_pending_acknowledgments()
                and recorded
            ):
                await self._acknowledge_reply_compactions(write.handle.compactions, recorded[0])
        if delivery.enqueue is not None:
            await self._run_reply_effects(delivery.enqueue.applied.post_commit)
            if delivery.enqueue.delivery_id is None:
                # The rule wrote no row, refusing it or ending the span without one; a retried write is not
                # refused: it resolves to the row already recorded.
                raise ReplyWriteRefusedError(delivery.enqueue.transition)
        if delivery.event_id is None:
            return refused_failure or (preparation_failures[-1] if preparation_failures else None)
        reply = None if write.handle is None else write.handle.reply
        if reply is None or reply.event_id is None:
            # The reply's create bound its event when Matrix acknowledged it; the span reads it from here on.
            reply = await self.deps.outbox.replies.load(write.reply_id)
            if reply is not None and write.handle is not None:
                write.handle.note_reply(reply)
        # Every row shows on the reply's original event, including a late-bound edit.
        event_id = delivery.event_id if reply is None or reply.event_id is None else reply.event_id
        assert delivery.enqueue is not None
        assert delivery.enqueue.delivery_id is not None
        assert delivery.enqueue.stage is not None
        if prepared.response_intent is None:
            assert prepared.payload is not None
            captured = dict(prepared.payload)
        else:
            captured = cast("_ResponseIntent", prepared.response_intent)["content"]
        return await self._acknowledged_delivery(
            delivery.enqueue.delivery_id,
            delivery.enqueue.stage,
            event_id,
            captured,
        )

    async def _acknowledge_reply_compactions(self, recorder: ReplyCompactions, row: ReplyRowEnqueue) -> None:
        """Consume entries only from the actual frozen row, not the regenerated payload of a retry."""
        if row.delivery_id is None or row.stage is None:
            return
        try:
            frozen = await self.deps.outbox.load_matrix_delivery(delivery_id=row.delivery_id, stage=row.stage)
        except Exception:
            self.deps.logger.exception(
                "Could not read reply row to acknowledge compaction entry",
                delivery_id=row.delivery_id,
            )
            return
        if (
            frozen is not None
            and not frozen.permanently_failed
            and not frozen.retired
            and frozen.reply_row is not None
            and not frozen.reply_row.placeholder_only
        ):
            content = (
                frozen.payload
                if frozen.payload is not None
                else frozen.response_intent.get("content")
                if frozen.response_intent is not None
                else None
            )
            if isinstance(content, Mapping):
                await recorder.mark_delivered(content.get(constants.COMPACTIONS_CONTENT_KEY))

    async def _run_reply_effects(self, effects: tuple[PostCommitEffect, ...]) -> None:
        """Run the work a committed reply transition left for after its commit."""
        if effects and self.deps.reply_effects is not None:
            await self.deps.reply_effects(effects)

    async def _after_reply_commit(self, applied: AppliedTransition) -> None:
        """Run what a committed reply transition left for after its commit, then deliver what its reply owes."""
        await self._run_reply_effects(applied.post_commit)
        if applied.transition.reply is not None:
            await self.settle_reply_debt(applied.transition.reply.reply_id)

    async def end_reply_span(self, handle: SpanHandle, decide: Decide) -> None:
        """Apply a span exit that writes nothing itself, then settle what it left owed."""
        await handle.runtime.decide(handle, decide)
        await self.settle_reply_debt(handle.reply_id)

    async def end_interrupted_span(
        self,
        handle: SpanHandle,
        target: MessageTarget,
        *,
        ending: Cancelled | Failed,
        delivery_started: bool,
        contact_turn: bool,
    ) -> FinalDeliveryOutcome | None:
        """End a span whose response was stopped, interrupted, or failed, as ``interrupted_end`` decides.

        A contact turn shows nothing in its contact room, so its note is only logged and its reply ends unshown.
        Returns the outcome of the terminal row it wrote, or ``None`` when the span ended without one.
        """
        reply = await self.deps.outbox.replies.load(handle.reply_id)
        assert reply is not None, "a span's reply exists while the span ends"
        end = interrupted_end(reply, ending, delivery_started=delivery_started)
        if end is not None and contact_turn:
            self.deps.logger.warning(
                "contact_turn_ended_unshown",
                reason=hook_failure_reason(ending),
                **target.log_context,
            )
            await self.end_reply_span(handle, suppress_decision(handle))
            return None
        if end is not None:
            return await self._end_reply_span_with_note(handle, target, state=end.state, note=end.note, ending=ending)
        await self.end_reply_span(handle, release_decision(handle))
        return None

    async def _end_reply_span_with_note(
        self,
        handle: SpanHandle,
        target: MessageTarget,
        *,
        state: ReplyState,
        note: Segment,
        ending: Cancelled | Failed,
    ) -> FinalDeliveryOutcome:
        """End a span with its terminal row: what the reply may show, plus one note.

        A Stop recorded meanwhile turns the note into the cancellation, and the returned ending with it.
        """
        stopped = False

        async def compose() -> _NoteRow:
            nonlocal stopped
            reply = await self.deps.outbox.replies.load(handle.reply_id)
            assert reply is not None, "a span's reply exists while the span ends"
            handle.note_reply(reply)
            # A Stop committed before this span ended; its note is the cancellation.
            stopped = stopped or reply.unapplied_stop
            row_state, row_note = (ReplyState.CANCELLED, note_segment(NoteKind.CANCELLED)) if stopped else (state, note)
            shown = _with_note(_shown_before(reply, handle), row_note)
            # An interruption's note keeps its sources pending, yet shows as a failure.
            rendered = render(shown, state=ReplyState.FAILED if row_state is ReplyState.ACTIVE else row_state)
            row_error_info = (
                with_error_fallback(ending.error_info, row_note.text)
                if not stopped and isinstance(ending, Failed) and row_state is ReplyState.FAILED
                else None
            )
            return _NoteRow(
                reply,
                terminal_write(handle, shown, state=row_state),
                rendered,
                target,
                error_info=row_error_info,
            )

        sent = await self._send_note(compose)
        reply, rendered, delivered = sent.row.reply, sent.row.rendered, sent.event_id
        # A transition that wrote no row, such as a restore, may still leave a button or a note owed.
        await self.settle_reply_debt(handle.reply_id)
        return FinalDeliveryOutcome(
            ending=Cancelled("user_stop") if stopped else ending,
            event_id=reply.event_id or delivered,
            is_visible_response=(reply.event_id or delivered) is not None,
            final_visible_body=rendered.body if delivered is not None else None,
            delivery_kind=None if delivered is None else ("edited" if reply.event_id else "sent"),
            tool_trace=rendered.tool_trace,
        )

    async def _send_note[T](
        self,
        compose: Callable[[], Awaitable[_NoteRow | T]],
        *,
        failed_deliveries: _FailedDeliveries | None = None,
    ) -> _SentNote | T:
        """Send the note row ``compose`` builds from its reply as it stands, building it again when the reply changed.

        ``compose`` returns something other than a row when the reply needs no note now; that value is returned.
        """
        while isinstance(row := await compose(), _NoteRow):
            try:
                event_id = await self._deliver_rendered_reply_write(
                    row.write,
                    row.target,
                    row.rendered,
                    event_id=row.reply.event_id,
                    model=row.model,
                    error_info=row.error_info,
                    provisional=row.provisional,
                    failed_deliveries=failed_deliveries,
                )
            except ReplyWriteRefusedError as refused:
                if refused.transition.outcome is ReplyOutcome.RECOMPUTE:
                    # The reply changed after this note was rendered; render it again.
                    continue
                return _SentNote(row, event_id=None, refused=True)
            return _SentNote(row, event_id=event_id, refused=False)
        return row

    async def _deliver_rendered_reply_write(
        self,
        write: ReplyWrite,
        target: MessageTarget,
        rendered: RenderedReply,
        *,
        event_id: str | None,
        model: Mapping[str, str] | None = None,
        error_info: Mapping[str, Any] | None = None,
        provisional: Mapping[str, Any] | None = None,
        failed_deliveries: _FailedDeliveries | None = None,
    ) -> str | None:
        """Send one rendered reply row as an edit of the reply's event, or as its create.

        Raises ``ReplyWriteRefusedError`` when the reply's rule writes no row. A running span's note keeps listing
        the compactions its answer ran, a running one included, which the client shows as interrupted.
        """
        handle_model = write.handle.reply_model if write.handle is not None else None
        resolved_model = handle_model if handle_model is not None else model
        resolved_provisional = _resolve_provisional_ai_run(
            write.handle,
            live_model=handle_model,
            fallback_model=resolved_model,
            shown_ai_run=write.shown.ai_run,
            provisional=provisional,
        )
        extra_content: dict[str, Any] = {
            constants.STREAM_STATUS_KEY: rendered.stream_status,
            **build_terminal_note_ai_run_metadata_content(
                rendered.stream_status,
                model=None if resolved_provisional is not None and "model" in resolved_provisional else resolved_model,
                error_info=error_info if rendered.stream_status == "error" else None,
                provisional=resolved_provisional,
            ),
        }
        compactions = write.handle.compactions.content() if write.handle is not None else None
        if compactions is not None:
            extra_content[constants.COMPACTIONS_CONTENT_KEY] = compactions
        return await self._send_reply_write(
            write,
            target,
            text=rendered.body,
            provenance=TurnOutput(write.shown.turn_restrictions),
            tool_trace=list(rendered.tool_trace) or None,
            extra_content=extra_content,
            event_id=event_id,
            failed_deliveries=failed_deliveries,
        )

    async def _send_reply_write(
        self,
        write: ReplyWrite,
        target: MessageTarget,
        *,
        text: str,
        provenance: TurnOutput,
        tool_trace: list[ToolTraceEntry] | None,
        extra_content: dict[str, Any],
        event_id: str | None,
        skip_mentions: bool = False,
        delivery_result: dict[str, object] | None = None,
        failed_deliveries: _FailedDeliveries | None = None,
    ) -> str | None:
        """Send one reply row as an edit of ``event_id``, or as the reply's create; return the event it shows on.

        Raises ``ReplyWriteRefusedError`` when the reply's rule writes no row.
        """
        if event_id is None:
            return await self.send_text(
                SendTextRequest(
                    target=target,
                    response_text=text,
                    provenance=provenance,
                    skip_mentions=skip_mentions,
                    tool_trace=tool_trace,
                    extra_content=extra_content,
                    delivery_result=delivery_result,
                    reply_write=write,
                    failed_deliveries=failed_deliveries,
                ),
            )
        edited = await self.edit_text(
            EditTextRequest(
                target=target,
                event_id=event_id,
                new_text=text,
                provenance=provenance,
                tool_trace=tool_trace,
                extra_content=extra_content,
                delivery_result=delivery_result,
                reply_write=write,
                failed_deliveries=failed_deliveries,
            ),
        )
        return event_id if edited else None

    async def supersede_replay(self, source_event_ids: tuple[str, ...]) -> bool | None:
        """Settle a superseded replay's sources with the reply they left.

        Returns ``None`` when no reply has those sources or it already ended
        without them, and ``False`` when the reply keeps them for the replay to
        run (see ``rl.replay_superseded``).
        """
        applied = await self.deps.outbox.replies.supersede_replay(source_event_ids, now_ns=time.time_ns())
        if applied is None or applied.transition.outcome is ReplyOutcome.DUPLICATE:
            return None
        if applied.transition.outcome is ReplyOutcome.DEFERRED:
            return False
        await self._after_reply_commit(applied)
        return True

    async def settle_unclaimed_reply(self, source_event_ids: tuple[str, ...], *, source_deleted: bool) -> bool:
        """End the reply an earlier attempt left for sources that became terminal before a claim.

        Returns whether a reply exists for them, whose records then own their settlement.
        """
        reply = await self.deps.outbox.replies.for_sources(source_event_ids)
        if reply is None:
            return False
        if reply.terminal or reply.current_span_id is not None:
            # A terminal reply keeps its answer; a span an older instance left
            # current is ended when this instance starts.
            return True
        applied = await self.deps.outbox.replies.decide(
            reply_id=reply.reply_id,
            span_id=reply.last_span_id,
            decide=terminal_source_decision(source_deleted=source_deleted),
        )
        await self._after_reply_commit(applied)
        return True

    async def pause_shown_reply(
        self,
        handle: SpanHandle,
        decide: Decide,
        *,
        enqueue: ReplyRowEnqueuer,
    ) -> bool:
        """Pause a reply whose create already showed the pause, with the continuation; return whether it paused."""
        enqueued = await enqueue(
            ReplyRowRequest(
                reply_id=handle.reply_id,
                span_id=handle.span_id,
                decide=decide,
                author_generation=handle.runtime.generation,
            ),
            PreparedReplyRow(payload={}),
        )
        if enqueued is None:
            return False
        handle.note(enqueued.applied)
        await self._run_reply_effects(enqueued.applied.post_commit)
        if not enqueued.transition.applied:
            raise ReplyWriteRefusedError(enqueued.transition)
        # The pause wrote nothing to Matrix, so the button the reply no longer shows goes now.
        await self.settle_reply_debt(handle.reply_id)
        return True

    async def write_approval_failure_note(
        self,
        event_id: str,
        *,
        approval_id: str,
        note: NoteKind,
        text: str,
        target: MessageTarget,
        model_name: str | None = None,
        error_info: Mapping[str, Any] | None = None,
        turn_restrictions: TurnRestrictions | None = None,
        silent_schedule: Mapping[str, str] | None = None,
    ) -> bool:
        """Show a failed approval's note on the reply it paused; ``text`` is an error note's.

        The note goes below what the reply showed, as on any reply. Returns
        whether the note was delivered; the continuation's finish then ends the
        reply.
        """

        async def compose() -> _NoteRow | bool:
            while True:
                reply = await self.deps.outbox.replies.for_event(event_id)
                assert reply is not None, "a continuation's paused reply exists while the continuation does"
                if reply.current_span_id is None or not await self._end_span_left_behind(reply, reply.current_span_id):
                    break
            span = await self.deps.outbox.replies.span(reply.last_span_id)
            assert span is not None, "a reply's last span exists"
            final = await self.deps.outbox.load_matrix_delivery(delivery_id=span.delivery_id, stage=DeliveryStage.FINAL)
            if final is not None:
                # An earlier settlement recorded the note; a retry resends it rather than writing another.
                if final.acknowledged_event_id is None and not final.permanently_failed:
                    with suppress(_DeliveryRefusedError):
                        await self._recovery_worker().send_reply_rows(reply.reply_id)
                    final = await self.deps.outbox.load_matrix_delivery(
                        delivery_id=span.delivery_id,
                        stage=DeliveryStage.FINAL,
                    )
                return final is not None and (final.acknowledged_event_id is not None or final.permanently_failed)
            # A Stop recorded meanwhile decides the note, as the finish decides the state.
            shown_note = NoteKind.CANCELLED if reply.unapplied_stop else note
            approval_note = note_segment(shown_note, text if shown_note is NoteKind.ERROR else None)
            live_handle = current_span()
            matching_handle = (
                live_handle if live_handle is not None and live_handle.reply_id == reply.reply_id else None
            )
            presentation = _shown_before(reply, matching_handle)
            if turn_restrictions is not None:
                presentation = presentation.with_turn_restrictions(turn_restrictions)
            shown = _with_note(presentation, approval_note)
            state = ReplyState.CANCELLED if shown_note is NoteKind.CANCELLED else ReplyState.FAILED
            write = approval_note_write(
                reply,
                span,
                shown,
                approval_id=approval_id,
                state=state,
                silent_schedule=silent_schedule,
            )
            live_model = matching_handle.reply_model if matching_handle is not None else None
            model = (
                live_model
                if live_model is not None
                else (model_payload(self.deps.runtime.config, model_name) if model_name is not None else None)
            )
            provisional = _resolve_provisional_ai_run(
                matching_handle,
                live_model=live_model,
                fallback_model=model,
                shown_ai_run=shown.ai_run,
            )
            return _NoteRow(
                reply,
                write,
                render(shown, state=state),
                target,
                model=model,
                error_info=with_error_fallback(error_info, approval_note.text)
                if shown_note is NoteKind.ERROR
                else None,
                provisional=provisional,
            )

        sent = await self._send_note(compose)
        if isinstance(sent, bool):
            return sent
        # A refused note means the reply ended otherwise; the continuation's finish reads its rows.
        return sent.refused or sent.event_id is not None

    async def _end_span_left_behind(self, reply: rl.Reply, span_id: str) -> bool:
        """End a resume an older bot instance left running on the reply; return whether it ended one."""
        generation = await self.deps.outbox.replies.active_generation()
        applied = await self.deps.outbox.replies.decide(
            reply_id=reply.reply_id,
            span_id=span_id,
            decide=lambda current, span: rl.span_left_behind(
                current,
                span,
                active_generation=generation,
                now_ns=time.time_ns(),
            ),
        )
        return applied.transition.applied

    async def fail_reply_dispatch(
        self,
        event_id: str,
        error_text: str,
        *,
        error_info: Mapping[str, Any] | None = None,
    ) -> bool:
        """Show a dispatch failure on the reply bound to one event before a span ran it.

        Returns whether a reply owns the event; its records then settle the
        sources and deliver the error.
        """
        reply = await self.deps.outbox.replies.for_event(event_id)
        if reply is None:
            return False
        now_ns = time.time_ns()
        applied = await self.deps.outbox.replies.decide(
            reply_id=reply.reply_id,
            span_id=reply.last_span_id,
            decide=lambda current, span: rl.dispatch_failed(
                current,
                span,
                error_text=error_text,
                error_info=error_info,
                now_ns=now_ns,
            ),
        )
        await self._after_reply_commit(applied)
        return True

    async def add_reply_stop_button(self, handle: SpanHandle, event_id: str) -> None:
        """Show the Stop button on a span's reply, best effort, and record it on the reply."""
        if handle.reply.stop_button_event_id is not None:
            # An earlier span of the reply already shows one.
            return
        if not handle.reply.running:
            # The reply ended before its button was sent; one sent as it ends is queued for removal below.
            return
        button_event_id = await send_stop_button(self._ready_client(), handle.reply.room_id, event_id)
        if button_event_id is None:
            return
        applied = await self.deps.outbox.replies.record_stop_button(
            handle.reply_id,
            button_event_id,
            now_ns=time.time_ns(),
        )
        if applied is None:
            return
        handle.note(applied)
        reply = applied.transition.reply
        if reply is not None and reply.redaction_pending:
            # The reply left active while the button was sent.
            await self.settle_reply_debt(handle.reply_id)

    async def stop_reply(self, event_id: str, receipt_order: int, *, room_id: str, may_wait: bool) -> bool:
        """Record a Stop on the reply it reaches and run what it left, cancelling the span or owing the note.

        A Stop on an event no reply is bound to yet, while a reply create in
        its room is unresolved, waits for that create, whose acknowledgement
        applies it. Returns whether a reply took the Stop or it waits for one.
        """
        recorded = await self.deps.outbox.replies.record_stop(
            event_id,
            room_id=room_id,
            receipt_order=receipt_order,
            may_wait=may_wait,
            now_ns=time.time_ns(),
        )
        if isinstance(recorded, bool):
            return recorded
        await self._after_reply_commit(recorded)
        return True

    async def stop_reply_by_id(self, reply_id: str, receipt_order: int) -> None:
        """Record a Stop on one reply, even before Matrix acknowledged its event, and run what it left."""
        recorded = await self.deps.outbox.replies.stop(reply_id, receipt_order=receipt_order, now_ns=time.time_ns())
        if recorded is not None:
            await self._after_reply_commit(recorded)

    async def accepts_reply_stop(self, event_id: str, room_id: str) -> bool:
        """Return whether a Stop reaction on this event reaches a running reply or a pending create."""
        return await self.deps.outbox.replies.accepts_stop(event_id, room_id)

    async def settle_reply_debt(self, reply_id: str, *, failed_deliveries: _FailedDeliveries | None = None) -> bool:
        """Redact what a reply owes removed and deliver its note; return whether both are settled.

        A span ending the reply and a background settlement, such as the one a row's acknowledgement starts, can
        overlap. One waits for the other, so nothing is redacted twice and neither returns while the other is still
        delivering what the reply owes. Recovery supplies its set of failed deliveries (even if empty), skips
        a busy reply, and does not wait out an upload outage.
        """
        lock = self._reply_debt_locks.get(reply_id)
        if lock is None:
            lock = asyncio.Lock()
            self._reply_debt_locks[reply_id] = lock
        if failed_deliveries is not None and lock.locked():
            return False
        async with lock:
            reply = await self.deps.outbox.replies.load(reply_id)
            if reply is None:
                return True
            done = [
                event_id for event_id in reply.redaction_pending if await self._redact_owed(reply.room_id, event_id)
            ]
            if done:
                await self.deps.outbox.replies.update(
                    reply_id,
                    lambda current: rl.redactions_done(current, tuple(done), now_ns=time.time_ns()),
                )
            note_settled = reply.owed_write is None or await self._flush_owed_write(
                reply_id,
                failed_deliveries=failed_deliveries,
            )
            return len(done) == len(reply.redaction_pending) and note_settled

    async def _redact_owed(self, room_id: str, event_id: str) -> bool:
        """Redact one event a reply owes removed; a failed attempt stays owed for the next settlement."""
        client = self.deps.runtime.client
        if client is None:
            return False
        try:
            response = await client.room_redact(room_id, event_id, reason="Reply removed")
        except Exception as error:
            self.deps.logger.warning("Owed reply redaction failed", event_id=event_id, error=str(error))
            return False
        if isinstance(response, nio.RoomRedactError) and response.status_code != "M_NOT_FOUND":
            self.deps.logger.error("Failed to redact message", event_id=event_id, error=str(response))
            return False
        # Gone already, with `M_NOT_FOUND`, is what the redaction was for.
        return True

    async def _flush_owed_write(self, reply_id: str, *, failed_deliveries: _FailedDeliveries | None = None) -> bool:
        """Send the owed note; return whether it was resolved or no longer needs sending."""

        async def compose() -> _NoteRow | None:
            reply = await self.deps.outbox.replies.load(reply_id)
            if reply is None or reply.owed_write is None:
                return None
            span = await self.deps.outbox.replies.span(reply.owed_write.span_id)
            assert span is not None, "an owed write names a span of its reply"
            owed = reply.owed_write
            if owed.note is NoteKind.RESTART:
                note = restart_note(config_change=replaced_for_config_change(span.bot_generation))
            else:
                note = note_segment(owed.note, owed.text)
            shown = _with_note(_shown_before(reply, None), note)
            final = await self.deps.outbox.load_matrix_delivery(delivery_id=span.delivery_id, stage=DeliveryStage.FINAL)
            write = owed_note_write(reply, span, shown, span_has_final=final is not None)
            target = MessageTarget.resolve(room_id=reply.room_id, thread_id=reply.thread_id, reply_to_event_id=None)
            return _NoteRow(
                reply,
                write,
                render(shown, state=reply.state),
                target,
                error_info=with_error_fallback(owed.error_info, note.text),
            )

        sent = await self._send_note(compose, failed_deliveries=failed_deliveries)
        if sent is None:
            return True
        current = await self.deps.outbox.replies.load(reply_id)
        if current is None:
            return True
        if current.owed_write is None:
            # Enqueue clears owed_write before the upload or send. A newly queued note
            # that is still unresolved will not have been counted by this pass's outbox scan.
            return sent.event_id is not None or not await self.deps.outbox.unresolved_reply_rows(reply_id)

        owed = sent.row.reply.owed_write
        if sent.refused or owed is None or current.owed_write != owed:
            return False
        if await self.deps.outbox.turn_membership_is_current(
            turn_id=sent.row.write.span.delivery_id,
            room_id=current.room_id,
        ):
            return False
        # A note the outbox refuses because the room's membership ended is never sent.
        self.deps.logger.warning("reply_owed_write_refused", reply_id=reply_id, note=owed.note)
        cleared = await self.deps.outbox.replies.update(
            reply_id,
            lambda latest: rl.owed_write_refused(latest, owed, now_ns=time.time_ns()),
        )
        remaining = None if cleared is None else cleared.transition.reply
        return remaining is None or remaining.owed_write is None

    async def send_text(self, request: SendTextRequest) -> str | None:
        """Send one response message to a room."""
        config = self.deps.runtime.config
        resolved_target = request.target
        if request.reply_write is not None:
            response_text, tool_trace = _reply_body(
                request.response_text,
                request.tool_trace,
                request.reply_write.shown,
            )
            request = replace(request, response_text=response_text, tool_trace=tool_trace)
        effective_thread_id = resolved_target.resolved_thread_id
        latest_thread_event_id = None
        if effective_thread_id is not None:
            latest_thread_event_id = await self.deps.resolver.deps.conversation_reader.latest_thread_event_id(
                room_id=resolved_target.room_id,
                thread_id=effective_thread_id,
                reply_to_event_id=resolved_target.reply_to_event_id,
            )
        content = room_message_formatter(
            self.deps.runtime.client,
            resolved_target.room_id,
            config,
            self.deps.runtime_paths,
        )(
            request.response_text,
            thread_event_id=effective_thread_id,
            reply_to_event_id=resolved_target.reply_to_event_id,
            latest_thread_event_id=latest_thread_event_id,
            tool_trace=request.tool_trace,
            extra_content=request.extra_content,
        )
        if request.skip_mentions:
            content[SKIP_MENTIONS_KEY] = True
        outcome = await self._send_content(request, resolved_target.room_id, content)
        if isinstance(outcome, DeliveredMatrixEvent):
            self.deps.logger.info("Sent response", event_id=outcome.event_id, **resolved_target.log_context)
            return outcome.event_id
        self._log_delivery_failure(
            outcome,
            durable=request.delivery_turn_id is not None or request.reply_write is not None,
            failed_event="Failed to send response to room",
            deferred_event="Deferred durable Matrix delivery to outbox recovery",
            refused_error="durable Matrix delivery was refused",
            **resolved_target.log_context,
        )
        return None

    async def send_route(self, room_id: str, content: dict[str, Any], *, provenance: OutboundProvenance) -> str | None:
        """Send a steward's hidden route event, a long one with its long-text file or not at all; return its event ID."""
        outcome = await send_message_outcome(
            self._ready_client(),
            room_id,
            content,
            provenance=provenance,
            message_type=ROUTE_EVENT_TYPE,
            sidecar_required=True,
        )
        return outcome.event_id if isinstance(outcome, DeliveredMatrixEvent) else None

    async def sent_route(self, room_id: str, source_event_ids: Sequence[str]) -> str | None:
        """Return the route this bot sent for exactly these messages, when the room's history since them holds one.

        Raises ``UnresolvedOpaqueRoomHistoryError`` when an event of this bot's that it cannot read may be that route.
        """
        return await find_route_event_id_via_room_messages(
            self._ready_client(),
            room_id,
            source_event_ids=source_event_ids,
        )

    async def _edit_content(
        self,
        request: EditTextRequest,
        room_id: str,
        content: dict[str, Any],
    ) -> MatrixSendOutcome | None:
        """Apply one edit, through the outbox when it is a durable write of a reply.

        Other edits -- a voice echo, a reconciliation update -- take the direct
        path: they are transport with no identity a restart can resolve.
        """
        client = self._ready_client()
        if request.reply_write is not None:
            return await self._deliver_reply_write(
                request.reply_write,
                target=request.target,
                content=content,
                provenance=request.provenance,
                new_text=request.new_text,
                result=request.delivery_result,
                failed_deliveries=request.failed_deliveries,
            )
        return await edit_message_outcome(
            client,
            room_id,
            request.event_id,
            content,
            request.new_text,
            provenance=request.provenance,
        )

    async def edit_text(self, request: EditTextRequest) -> bool:
        """Edit one existing response message."""
        config = self.deps.runtime.config
        target = request.target
        if request.reply_write is not None:
            new_text, tool_trace = _reply_body(request.new_text, request.tool_trace, request.reply_write.shown)
            request = replace(request, new_text=new_text, tool_trace=tool_trace)
        # The edit envelope discards any pre-existing relation before adding m.replace.
        content = room_message_formatter(self.deps.runtime.client, target.room_id, config, self.deps.runtime_paths)(
            request.new_text,
            tool_trace=request.tool_trace,
            extra_content=request.extra_content,
        )

        outcome = await self._edit_content(request, target.room_id, content)
        if isinstance(outcome, DeliveredMatrixEvent):
            self.deps.logger.info("Edited message", event_id=request.event_id, **target.log_context)
            return True
        self._log_delivery_failure(
            outcome,
            durable=request.reply_write is not None,
            failed_event="Failed to edit message",
            deferred_event="Deferred durable Matrix edit to outbox recovery",
            refused_error="durable Matrix edit was refused",
            event_id=request.event_id,
            **target.log_context,
        )
        return False

    def _log_delivery_failure(
        self,
        outcome: MatrixDeliveryFailure | None,
        *,
        durable: bool,
        failed_event: str,
        deferred_event: str,
        refused_error: str,
        **log_context: object,
    ) -> None:
        http_status = outcome.status if isinstance(outcome, MatrixDeliveryFailure) else None
        if durable and is_transient_homeserver_status(http_status):
            self.deps.logger.warning(deferred_event, http_status=http_status, **log_context)
            return
        self.deps.logger.error(
            failed_event,
            error=_matrix_delivery_failure_reason(outcome)
            if isinstance(outcome, MatrixDeliveryFailure)
            else refused_error,
            http_status=http_status,
            **log_context,
        )

    async def _prepare_silent_run(
        self,
        request: FinalDeliveryRequest,
        handle: SpanHandle,
        reply: rl.Reply | None,
        suppression: Suppression,
        snapshot: _SilentRunSnapshot,
    ) -> tuple[str, dict[str, Any]] | None:
        """Build a fitted audit for an unshown schedule; the enqueue rechecks the locked reply."""
        source = handle.silent_schedule
        if (
            source is None
            or request.identity.contact_turn
            or suppression not in (Suppression.SILENT_NO_REPORT, Suppression.HOOK)
            or request.existing_event_id is not None
            or reply is None
            or reply.event_id is not None
            or reply.unapplied_stop
        ):
            return None
        agent_name = self.deps.agent_name
        room_id = request.target.room_id
        metadata: dict[str, Any] = {
            "version": 1,
            **source,
            "reply_id": handle.reply_id,
            "agent_name": agent_name,
            "outcome": "no_report" if suppression is Suppression.SILENT_NO_REPORT else "suppressed",
            "started_at_ms": handle.reply.created_at_ns // 1_000_000,
            "ended_at_ms": time.time_ns() // 1_000_000,
        }
        if prompt := request.identity.response_envelope.body[:200]:
            metadata["prompt_preview"] = prompt
        captured_trace, ai_run_content = snapshot
        _ensure_terminal_ai_run_metadata(
            ai_run_content,
            reply_model=handle.reply_model,
            provisional=handle.ai_run_progress.payload(fallback_model=handle.reply_model),
            edited_existing=False,
            required=True,
        )
        content = {
            constants.SUPPRESS_PUSH_KEY: True,
            constants.SILENT_SCHEDULE_CLEARTEXT_KEY: True,
            constants.SOURCE_KIND_KEY: SILENT_SCHEDULE_SOURCE_KIND,
            constants.SILENT_SCHEDULE_RUN_CONTENT_KEY: metadata,
            **ai_run_content,
            **await _silent_run_trace(handle, captured_trace),
        }
        if thread_id := source.get("thread_id"):
            content["m.relates_to"] = {"rel_type": "m.reference", "event_id": thread_id}
        client = self._ready_client()
        # Namespace the outbox identity independently of the visible reply, using its logical trigger.
        delivery_id = str(
            uuid5(
                NAMESPACE_URL,
                json.dumps([constants.SILENT_SCHEDULE_RUN_EVENT_TYPE, room_id, source["trigger_event_id"], agent_name]),
            ),
        )
        frozen = matrix_delivery_payload(self.deps.outbox.principal_id, delivery_id, DeliveryStage.FINAL, content)
        return delivery_id, fit_silent_run_content(
            frozen,
            fits_wire=lambda value: fits_one_event(
                client,
                room_id,
                value,
                room_encrypted=True,  # A plaintext room may enable encryption before the row retries.
                message_type=constants.SILENT_SCHEDULE_RUN_EVENT_TYPE,
            ),
        )

    async def _settle_silent_run(
        self,
        handle: SpanHandle,
        decide: Decide,
        delivery_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Once settled, only the frozen outbox row may retry, never the model or its tools."""

        async def record() -> bool:
            applied, enqueued = await self.deps.outbox.settle_silent_run(
                reply_id=handle.reply_id,
                span_id=handle.span_id,
                author_generation=handle.runtime.generation,
                decide=decide,
                delivery_id=delivery_id,
                payload=payload,
            )
            await handle.runtime.committed(applied, handle)
            return enqueued

        if await run_coroutine_until_complete(record()):
            try:
                await self._silent_run_worker().flush(delivery_id=delivery_id, stage=DeliveryStage.FINAL)
            except Exception:
                self.deps.logger.exception("Silent schedule audit deferred to outbox recovery", delivery_id=delivery_id)

    async def deliver_final(
        self,
        request: FinalDeliveryRequest,
    ) -> FinalDeliveryOutcome:
        """Run final delivery under the fixed shutdown diagnostic boundary."""
        with response_shutdown_phase(ResponseShutdownPhase.FINAL_DELIVERY):
            return await self._deliver_final(request)

    async def _deliver_final(  # noqa: C901, PLR0911
        self,
        request: FinalDeliveryRequest,
    ) -> FinalDeliveryOutcome:
        """Apply before_response hooks and write the reply span's answer as its terminal row."""
        handle = current_span()
        if handle is None or handle.exited:
            # Only a running reply span writes an answer; one that ended meanwhile writes nothing.
            return _refused_reply_outcome(None, request, request.tool_trace, request.extra_content)
        handle.base = handle.base.with_turn_restrictions(request.identity.response_envelope.origin.restrictions)
        snapshot = _capture_silent_run(request, handle)
        try:
            draft = await self.deps.response_hooks.apply_before_response(
                identity=request.identity,
                response_text=request.response_text,
                tool_trace=request.tool_trace,
                extra_content=request.extra_content,
            )
        except asyncio.CancelledError:
            # The span's exit writes the cancellation through the reply's records.
            raise
        except Exception:
            self.deps.logger.exception(
                "message:before_response hook failed",
                correlation_id=request.identity.correlation_id,
            )
            return await self._reply_hook_failed(request, handle)
        suppression_reason = await answer_suppression(
            draft,
            request.identity,
            entity_name=self.deps.agent_name,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
        )
        if suppression_reason is Suppression.SILENT_NO_REPORT and request.existing_event_id is not None:
            # A silent schedule's answer that reports nothing completes the message its reply already shows, the one
            # its approval pause showed, without the no-report token, so its approval finishes, resumed or approved in
            # place; with nothing left to show it ends with the nothing-to-show note's text, never its placeholder.
            # Redacting the message would cut the run from history.
            shown = constants.without_no_report_lines(draft.response_text)
            draft.response_text = shown or note_segment(NoteKind.NOTHING_TO_SHOW).text
        elif suppression_reason is not None:
            return await self._suppress_final(request, handle, draft, suppression_reason, snapshot=snapshot)

        interactive_response = interactive.parse_and_format_interactive(draft.response_text, extract_mapping=True)
        display_text = interactive_response.formatted_text
        delivery_extra_content = dict(draft.extra_content or {})
        if interactive_response.interactive_metadata is not None:
            delivery_extra_content.update(
                interactive.build_prompt_content(
                    interactive_response.interactive_metadata,
                    creator_agent=self.deps.agent_name,
                    source_event_id=request.identity.response_envelope.source_event_id,
                ),
            )
        reply_write = terminal_write(
            handle,
            handle.presentation(display_text, tuple(draft.tool_trace or ())),
            state=ReplyState.COMPLETED,
        )
        if reply_write.placeholder_only:
            # Nothing to show: the span's end notes that the turn ended, as a stream's does.
            return FinalDeliveryOutcome(
                ending=Failed(FailureCause.NOTHING_TO_SHOW),
                tool_trace=tuple(draft.tool_trace or ()),
                extra_content=draft.extra_content,
            )
        # What the reply shows is what its outcome reports and freezes, earlier spans' work included.
        shown_text, _shown_trace = _reply_body(display_text, draft.tool_trace, reply_write.shown)
        delivery_result: dict[str, object] | None = None
        metadata = interactive_response.interactive_metadata
        if handle.span.kind is rl.SpanKind.APPROVAL_RESUME:
            # Recovery after a restart registers an approved run's question from its frozen answer.
            delivery_result = None if metadata is None else {"interactive": metadata.to_metadata()}

        edited_event_id = request.existing_event_id
        if edited_event_id is not None:
            # The answer replaces an earlier visible message, so mark it finished as a streamed final does.
            delivery_extra_content[constants.STREAM_STATUS_KEY] = constants.STREAM_STATUS_COMPLETED
        _ensure_terminal_ai_run_metadata(
            delivery_extra_content,
            reply_model=handle.reply_model,
            provisional=handle.ai_run_progress.payload(fallback_model=handle.reply_model),
            edited_existing=edited_event_id is not None,
        )
        await self._maybe_suppress_final_push(
            delivery_extra_content,
            target=request.target,
            identity=request.identity,
            has_interactive_prompt=interactive_response.interactive_metadata is not None,
        )
        try:
            event_id = await self._send_reply_write(
                reply_write,
                request.target,
                text=display_text,
                provenance=self._reply_provenance(request.identity, handle),
                tool_trace=draft.tool_trace,
                extra_content=delivery_extra_content,
                event_id=edited_event_id,
                skip_mentions=request.skip_mentions,
                delivery_result=delivery_result,
            )
        except ReplyWriteRefusedError as refused:
            return _refused_reply_outcome(refused, request, draft.tool_trace, draft.extra_content)
        if event_id is None:
            if _answer_owed(handle):
                # The answer's row is recorded but not in the room yet: its sources went with the row, recovery sends
                # it, and only a permanent refusal changes the reply.
                return FinalDeliveryOutcome(ending=Owed())
            return FinalDeliveryOutcome(
                ending=Failed(FailureCause.DELIVERY_FAILED),
                # A failed edit leaves the earlier message visible.
                event_id=edited_event_id,
                is_visible_response=edited_event_id is not None,
                tool_trace=tuple(draft.tool_trace or ()),
                extra_content=delivery_extra_content,
            )
        return FinalDeliveryOutcome(
            ending=Completed(),
            event_id=event_id,
            is_visible_response=True,
            final_visible_body=display_text if edited_event_id is None else shown_text,
            delivery_kind="sent" if edited_event_id is None else "edited",
            tool_trace=tuple(draft.tool_trace or ()),
            extra_content=delivery_extra_content,
            interactive_metadata=interactive_response.interactive_metadata,
        )

    async def _suppress_final(
        self,
        request: FinalDeliveryRequest,
        handle: SpanHandle,
        draft: ResponseDraft,
        suppression_reason: Suppression,
        *,
        snapshot: _SilentRunSnapshot,
    ) -> FinalDeliveryOutcome:
        """Keep suppression in force even when preparing its silent audit fails."""
        self.deps.logger.info(
            "Response suppressed",
            response_kind=request.identity.response_kind,
            source_event_id=request.identity.response_envelope.source_event_id,
            correlation_id=request.identity.correlation_id,
            suppression_reason=suppression_reason.value,
        )
        reply = await self.deps.outbox.replies.load(handle.reply_id)
        try:
            audit = await self._prepare_silent_run(request, handle, reply, suppression_reason, snapshot)
        except Exception:
            self.deps.logger.exception("Could not prepare silent schedule audit", reply_id=handle.reply_id)
            audit = None
        return await self._end_unshown(
            handle,
            reply,
            suppress_decision(handle),
            ending=Suppressed(suppression_reason),
            tool_trace=draft.tool_trace,
            extra_content=draft.extra_content,
            audit=audit,
        )

    async def _reply_hook_failed(
        self,
        request: FinalDeliveryRequest,
        handle: SpanHandle,
    ) -> FinalDeliveryOutcome:
        """A before-response hook raised for a reply span."""
        reply = await self.deps.outbox.replies.load(handle.reply_id)
        silent = request.identity.response_envelope.source_kind == SILENT_SCHEDULE_SOURCE_KIND
        if silent and reply is not None and (reply.event_id is None or reply.placeholder_only):
            # A silent schedule reports its failure durably.
            note = note_segment(NoteKind.ERROR, _BEFORE_RESPONSE_HOOK_FAILURE_TEXT)
            return await self._end_reply_span_with_note(
                handle,
                request.target,
                state=ReplyState.FAILED,
                note=note,
                ending=Failed(FailureCause.HOOK_FAILED),
            )
        return await self._end_unshown(
            handle,
            reply,
            suppress_decision(handle, reason="hook_failed"),
            ending=Failed(FailureCause.HOOK_FAILED),
            tool_trace=request.tool_trace,
            extra_content=request.extra_content,
        )

    async def _end_unshown(
        self,
        handle: SpanHandle,
        reply: rl.Reply | None,
        decide: Decide,
        *,
        ending: Failed | Suppressed,
        tool_trace: list[ToolTraceEntry] | None,
        extra_content: dict[str, Any] | None,
        audit: tuple[str, dict[str, Any]] | None = None,
    ) -> FinalDeliveryOutcome:
        """End a span whose answer is not shown; the outcome names what the reply showed before, if anything."""
        if audit is None:
            await self.end_reply_span(handle, decide)
        else:
            await self._settle_silent_run(handle, decide, *audit)
            await self.settle_reply_debt(handle.reply_id)
        event_id = None if reply is None or reply.placeholder_only else reply.event_id
        return FinalDeliveryOutcome(
            ending=ending,
            event_id=event_id,
            is_visible_response=event_id is not None,
            tool_trace=tuple(tool_trace or ()),
            extra_content=extra_content,
        )

    async def _send_compaction_lifecycle_start(
        self,
        *,
        target: MessageTarget,
        reply_to_event_id: str | None,
        event: CompactionLifecycleStart,
    ) -> str | None:
        """Send the foreground compaction lifecycle notice."""
        body = "Compacting history..."
        notice_metadata: dict[str, object] = {
            "version": 3,
            "status": "running",
            "mode": event.mode,
            "session_id": event.session_id,
            "scope": event.scope,
            "summary_model": event.summary_model,
            "before_tokens": event.before_tokens,
            "history_budget_tokens": event.history_budget_tokens,
            "runs_before": event.runs_before,
        }
        if event.threshold_tokens is not None:
            notice_metadata["threshold_tokens"] = event.threshold_tokens
        content = build_message_content(
            body,
            formatted_body=f"<em>{html_escape(body)}</em>",
            thread_event_id=target.resolved_thread_id,
            reply_to_event_id=reply_to_event_id,
            extra_content={
                "msgtype": "m.notice",
                constants.COMPACTION_NOTICE_CONTENT_KEY: notice_metadata,
                SKIP_MENTIONS_KEY: True,
            },
        )
        outcome = await send_message_outcome(
            self._ready_client(),
            target.room_id,
            content,
            provenance=UNRESTRICTED_OUTPUT,
        )
        delivered = outcome if isinstance(outcome, DeliveredMatrixEvent) else None
        if delivered is not None:
            self.deps.logger.info("Sent compaction lifecycle notice", event_id=delivered.event_id, **target.log_context)
            return delivered.event_id
        self.deps.logger.error("Failed to send compaction lifecycle notice", **target.log_context)
        return None

    async def _edit_compaction_lifecycle_progress(
        self,
        *,
        target: MessageTarget,
        event: CompactionLifecycleProgress,
    ) -> None:
        """Edit the foreground compaction lifecycle notice after progress."""
        if event.notice_event_id is None:
            return
        await self._edit_compaction_lifecycle_notice(
            target=target,
            event_id=event.notice_event_id,
            body=event.format_notice(),
            metadata=event.to_notice_metadata(),
        )

    async def _edit_compaction_lifecycle_success(
        self,
        *,
        target: MessageTarget,
        outcome: CompactionOutcome,
    ) -> None:
        """Edit the foreground compaction lifecycle notice after success."""
        if outcome.lifecycle_notice_event_id is None:
            return
        await self._edit_compaction_lifecycle_notice(
            target=target,
            event_id=outcome.lifecycle_notice_event_id,
            body=outcome.format_notice(),
            metadata=outcome.to_notice_metadata(),
        )

    async def _edit_compaction_lifecycle_failure(
        self,
        *,
        target: MessageTarget,
        event: CompactionLifecycleFailure,
    ) -> None:
        """Edit the foreground compaction lifecycle notice after failure."""
        if event.notice_event_id is None:
            return
        body = f"Compaction failed; continuing without compaction. {event.failure_reason}"
        await self._edit_compaction_lifecycle_notice(
            target=target,
            event_id=event.notice_event_id,
            body=body,
            metadata={
                "version": 3,
                "status": event.status,
                "mode": event.mode,
                "session_id": event.session_id,
                "scope": event.scope,
                "summary_model": event.summary_model,
                "duration_ms": event.duration_ms,
                "failure_reason": event.failure_reason,
                "history_budget_tokens": event.history_budget_tokens,
            },
        )

    async def _edit_compaction_lifecycle_notice(
        self,
        *,
        target: MessageTarget,
        event_id: str,
        body: str,
        metadata: dict[str, object],
    ) -> None:
        # Same as ``edit_text``: this content is wrapped by ``build_edit_event_content``,
        # which discards ``m.relates_to``, so neither the thread relation nor the
        # latest-thread lookup that completes it survives to the wire. Passing
        # ``thread_event_id`` without a resolved fallback would also trip the thread-relation
        # assertion in ``build_thread_relation``.
        content = build_message_content(
            body,
            formatted_body=f"<em>{html_escape(body).replace(chr(10), '<br/>')}</em>",
            extra_content={
                "msgtype": "m.notice",
                constants.COMPACTION_NOTICE_CONTENT_KEY: metadata,
                SKIP_MENTIONS_KEY: True,
            },
        )
        outcome = await edit_message_outcome(
            self._ready_client(),
            target.room_id,
            event_id,
            content,
            body,
            provenance=UNRESTRICTED_OUTPUT,
        )
        delivered = outcome if isinstance(outcome, DeliveredMatrixEvent) else None
        if delivered is not None:
            self.deps.logger.info("Edited compaction lifecycle notice", event_id=event_id, **target.log_context)
            return
        self.deps.logger.error("Failed to edit compaction lifecycle notice", event_id=event_id, **target.log_context)

    async def deliver_stream(
        self,
        request: StreamingDeliveryRequest,
    ) -> StreamTransportOutcome:
        """Run streaming transport under the fixed shutdown diagnostic boundary."""
        with response_shutdown_phase(ResponseShutdownPhase.STREAMING_RESPONSE):
            return await self._deliver_stream(request)

    def _reply_provenance(self, identity: ResponseIdentity, handle: SpanHandle) -> TurnOutput:
        """Propagate the reply's denials and, separately, whom the turn acts for."""
        requester = identity.response_envelope.requester_id
        return TurnOutput(
            handle.base.turn_restrictions,
            acting_requester=requester
            if is_access_checked_requester_id(
                requester,
                self.deps.runtime.config,
                self.deps.runtime_paths,
            )
            else None,
        )

    async def _maybe_suppress_final_push(
        self,
        extra_content: dict[str, Any],
        *,
        target: MessageTarget,
        identity: ResponseIdentity,
        has_interactive_prompt: bool,
    ) -> None:
        """Tag a finalized reply with suppress_push when background work continues."""
        if (
            not has_interactive_prompt
            and not is_error_ai_run(extra_content)
            and await self._should_suppress_final_push(target, identity)
        ):
            extra_content[constants.SUPPRESS_PUSH_KEY] = True

    async def _should_suppress_final_push(
        self,
        target: MessageTarget,
        identity: ResponseIdentity,
    ) -> bool:
        """Return whether a finalized reply should suppress push while background work stays active."""
        if self.deps.should_suppress_final_push is None:
            return False
        return await self.deps.should_suppress_final_push(target, identity)

    async def _deliver_stream(
        self,
        request: StreamingDeliveryRequest,
    ) -> StreamTransportOutcome:
        """Send one streaming Matrix response."""
        client = self._ready_client()
        config = self.deps.runtime.config
        # The turn this stream answers, whose membership gates its transport.
        delivery_turn_id = request.identity.response_envelope.source_event_id
        latest_thread_event_id = await self.deps.resolver.deps.conversation_reader.latest_thread_event_id(
            room_id=request.target.room_id,
            thread_id=request.target.resolved_thread_id,
            reply_to_event_id=request.target.reply_to_event_id,
            existing_event_id=request.existing_event_id,
        )
        handle = current_span()
        assert handle is not None, "every reply stream runs in its reply span"
        handle.base = handle.base.with_turn_restrictions(request.identity.response_envelope.origin.restrictions)
        provenance = self._reply_provenance(request.identity, handle)
        reply_hooks = self._reply_stream_hooks(handle, request.target, provenance)
        return await send_streaming_response(
            client,
            request.target,
            config,
            self.deps.runtime_paths,
            request.response_stream,
            streaming_cls=request.streaming_cls,
            show_tool_calls=request.show_tool_calls,
            existing_event_id=request.existing_event_id,
            adopt_existing_placeholder=request.adopt_existing_placeholder,
            # A live view, because the caller keeps adding run metadata to its dict while the stream runs.
            provenance=provenance,
            extra_content=request.extra_content,
            tool_trace_collector=request.tool_trace_collector,
            compactions=request.compactions,
            active_model=lambda: handle.reply_model,
            ai_run_progress=handle.ai_run_progress,
            pipeline_timing=request.pipeline_timing,
            visible_event_id_callback=request.visible_event_id_callback,
            visible_progress_callback=request.visible_progress_callback,
            pending_mid_turn_callback=request.pending_mid_turn_callback,
            latest_thread_event_id=latest_thread_event_id,
            final_text_transform=self._final_text_transform(request.identity),
            transport_is_current=self._stream_transport_gate(delivery_turn_id, request.target.room_id),
            interactive_creator_agent=self.deps.agent_name,
            interactive_source_event_id=delivery_turn_id,
            allow_new_terminal_message=request.allow_new_terminal_message,
            placeholder_ready=request.placeholder_ready,
            suppress_final_push=lambda: self._should_suppress_final_push(request.target, request.identity),
            resolved_in_turn=request.resolved_in_turn,
            # What a stopped attempt at the reply showed; the stream continues below it.
            resumed=handle.resumed,
            initial_send=reply_hooks.initial_send,
            terminal_send=reply_hooks.terminal_send,
            terminal_edit=reply_hooks.terminal_edit,
            progress_write_ahead=reply_hooks.progress_write_ahead,
            progress_delivered=reply_hooks.progress_delivered,
        )

    def _reply_stream_hooks(  # noqa: C901
        self,
        handle: SpanHandle,
        target: MessageTarget,
        provenance: TurnOutput,
    ) -> _ReplyStreamHooks:
        """Return the streamer callbacks that make a span's stream a durable reply.

        The first visible create and every terminal update become the reply's
        rows; each direct progress edit is recorded before it is sent and
        confirmed by the next write.
        """

        def shown(progress: ProgressState) -> Presentation:
            if isinstance(whole := progress.provenance, Presentation):
                ai_run = handle.ai_run_progress.payload(fallback_model=handle.reply_model)
                return replace(whole, ai_run=ai_run) if ai_run is not None else whole
            return handle.presentation(
                progress.text,
                progress.tool_trace,
                team_state=progress.presentation_state,
            )

        async def deliver(
            write: ReplyWrite,
            *,
            content: dict[str, Any],
            new_text: str | None,
        ) -> DeliveredMatrixEvent | None:
            """Deliver one stream row; a Stop committed after it was rendered ends the stream instead."""
            self._ready_client()
            try:
                outcome = await self._deliver_reply_write(
                    write,
                    target=target,
                    content=content,
                    provenance=provenance,
                    # A create's text is its content's body; an edit names its new text.
                    new_text=new_text,
                    result=None,
                )
            except ReplyWriteRefusedError as refused:
                if refused.transition.outcome is not ReplyOutcome.RECOMPUTE:
                    return None
                # The span's Stop path writes the reply from here.
                raise asyncio.CancelledError(USER_STOP_CANCEL_MSG) from refused
            return outcome if isinstance(outcome, DeliveredMatrixEvent) else None

        async def initial_send(
            client: nio.AsyncClient,
            room_id: str,
            content: dict[str, Any],
            display_text: str,
            *,
            progress: ProgressState,
        ) -> DeliveredMatrixEvent | None:
            # A create sends its content as rendered; only an edit names its new text.
            del client, room_id, display_text
            return await deliver(
                initial_write(handle, shown(progress), placeholder_only=progress.placeholder_only),
                content=content,
                new_text=None,
            )

        # A stream writes a terminal update only once it finished, so the update is the reply's answer; one that
        # showed only its placeholder answered nothing, and the span's end notes that.

        def terminal(progress: ProgressState) -> ReplyWrite:
            if progress.untransformed_text is None:
                return terminal_write(handle, shown(progress), state=ReplyState.COMPLETED)
            # The final transform reshaped the whole reply: that is what it
            # shows from now on, and the span's own answer stays canonical.
            whole = replace(
                handle.base,
                segments=(
                    Segment(kind="answer", text=progress.text, span_id=handle.span_id, tool_trace=progress.tool_trace),
                ),
                trailing_note=None,
                ai_run=handle.ai_run_progress.payload(fallback_model=handle.reply_model),
            )
            canonical = shown(replace(progress, text=progress.untransformed_text))
            return terminal_write(handle, canonical, state=ReplyState.COMPLETED, frozen_display=whole)

        async def terminal_send(
            client: nio.AsyncClient,
            room_id: str,
            content: dict[str, Any],
            display_text: str,
            *,
            progress: ProgressState,
        ) -> DeliveredMatrixEvent | None:
            # A create sends its content as rendered; only an edit names its new text.
            del client, room_id, display_text
            if progress.placeholder_only:
                return None
            return await deliver(terminal(progress), content=content, new_text=None)

        async def terminal_edit(
            client: nio.AsyncClient,
            room_id: str,
            event_id: str,
            content: dict[str, Any],
            display_text: str,
            *,
            progress: ProgressState,
        ) -> DeliveredMatrixEvent | None:
            del client, room_id
            if progress.placeholder_only:
                return DeliveredMatrixEvent(event_id=event_id, content_sent=content)
            return await deliver(terminal(progress), content=content, new_text=display_text)

        async def progress_write_ahead(progress: ProgressState, *, shown_live: bool = False) -> ProgressPermission:
            return await handle.runtime.write_ahead(handle, shown(progress), shown_live=shown_live)

        def progress_delivered(progress: ProgressState, event_id: str) -> None:
            handle.unconfirmed_progress = ReplyProgressConfirmation(
                event_id=event_id,
                placeholder_only=progress.placeholder_only,
            )

        return _ReplyStreamHooks(
            initial_send=initial_send,
            terminal_send=terminal_send,
            terminal_edit=terminal_edit,
            progress_write_ahead=progress_write_ahead,
            progress_delivered=progress_delivered,
        )

    def stream_progress(
        self,
        *,
        target: MessageTarget,
        event_id: str,
        identity: ResponseIdentity,
        show_tool_calls: bool,
        extra_content: dict[str, Any] | None = None,
        visible_progress_callback: Callable[[str, Sequence[ToolTraceEntry]], None] | None = None,
        pending_mid_turn_callback: Callable[[], tuple[dict[str, str], ...]] | None = None,
    ) -> AbstractAsyncContextManager[ProgressPublisher]:
        """Stream live progress into an existing reply whose terminal delivery the caller owns.

        Each publication is the span's own answer; once the reply also shows
        earlier spans' work, such as a resume below a replay's stopped attempt,
        the stream sends the whole reply so that work stays.
        """
        handle = current_span()
        assert handle is not None, "progress streams into the reply of the span that runs it"
        handle.base = handle.base.with_turn_restrictions(identity.response_envelope.origin.restrictions)
        provenance = TurnOutput(handle.base.turn_restrictions)
        hooks = self._reply_stream_hooks(handle, target, provenance)
        progress = stream_progress_edits(
            self._ready_client(),
            target,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            event_id=event_id,
            show_tool_calls=show_tool_calls,
            extra_content=dict(extra_content) if extra_content is not None else None,
            provenance=provenance,
            active_model=lambda: handle.reply_model,
            ai_run_progress=handle.ai_run_progress,
            visible_progress_callback=visible_progress_callback,
            pending_mid_turn_callback=pending_mid_turn_callback,
            transport_is_current=self._stream_transport_gate(
                identity.response_envelope.source_event_id,
                target.room_id,
            ),
            # The reply's records hear of each progress edit before it is sent.
            progress_write_ahead=hooks.progress_write_ahead,
            progress_delivered=hooks.progress_delivered,
        )
        if all(segment.span_id == handle.span_id for segment in handle.base.segments):
            return progress
        return _whole_reply_progress(progress, handle)

    def _stream_transport_gate(
        self,
        turn_id: str,
        room_id: str,
    ) -> Callable[[], Awaitable[bool]]:
        """Return the check that stops a stream editing into an ended membership.

        Progressive edits never reach the outbox, so the durable refusal that
        protects the terminal delivery does not protect them. Without this, a
        turn that began before a fence keeps writing into a conversation the
        fence deleted, for as long as the model keeps producing text.
        """

        async def transport_is_current() -> bool:
            return await self.deps.outbox.turn_membership_is_current(turn_id=turn_id, room_id=room_id)

        return transport_is_current

    async def _capture_response_intent(
        self,
        target: MessageTarget,
        content: dict[str, Any],
        *,
        provenance: OutboundProvenance,
        new_text: str | None = None,
    ) -> _ResponseIntent | MatrixDeliveryFailure:
        """Admit the room and snapshot volatile inline-media descriptors before enqueue."""
        encryption = await resolve_room_encryption_outcome(
            self._ready_client(),
            target.room_id,
            operation="prepare_durable_delivery",
        )
        if isinstance(encryption, MatrixDeliveryFailure):
            return encryption
        intent: _ResponseIntent = {
            "content": attach_inline_media(stamped(content, provenance), target.room_id, room_encrypted=encryption),
            "continuation_reply_to_event_id": target.reply_to_event_id,
        }
        if new_text is not None:
            intent["new_text"] = new_text
        return intent

    async def _prepare_unattempted_delivery(
        self,
        pending: MatrixDelivery,
        *,
        resolved_edits_event_id: str | None,
        for_recovery: bool,
        on_failure: Callable[[MatrixDeliveryFailure], None] | None = None,
    ) -> bool:
        """Materialize the actual event and any continuations before the first claim."""
        assert pending.response_intent is not None
        intent = cast("_ResponseIntent", pending.response_intent)
        client = self._ready_client()
        room_id = pending.room_id
        encryption = await resolve_room_encryption_outcome(client, room_id, operation="prepare_durable_delivery")
        if isinstance(encryption, MatrixDeliveryFailure):
            if on_failure is not None:
                on_failure(encryption)
            return False
        edits_event_id = resolved_edits_event_id or pending.edits_event_id
        content = intent["content"]
        if edits_event_id is not None:
            content = build_edit_event_content(
                event_id=edits_event_id,
                new_content=content,
                new_text=intent.get("new_text") or str(content.get("body", "")),
            )
        payload = attach_inline_media(
            matrix_delivery_payload(self.deps.outbox.principal_id, pending.delivery_id, pending.stage, content),
            room_id,
            room_encrypted=encryption,
        )
        split = self.deps.runtime.config.defaults.large_message_strategy == "split"
        wire_content = fit_reasoning_to_ordinary_event(
            client,
            room_id,
            payload,
            room_encrypted=True,
            size_limit=first_segment_target_bytes(payload, room_encrypted=encryption) if split else None,
        )
        segmented = (
            segment_matrix_content(
                wire_content,
                room_encrypted=encryption,
                continuation_thread_id=pending.thread_id,
                continuation_reply_to_event_id=edits_event_id or intent["continuation_reply_to_event_id"],
            )
            if split
            else None
        )
        result = pending.result
        if segmented is not None:
            prepared = segmented.first
            result = {**(result or {}), _SEGMENT_PAYLOADS_RESULT_KEY: list(segmented.continuations)}
            self.deps.logger.info(
                "Prepared lossless Matrix response segmentation",
                delivery_id=pending.delivery_id,
                stage=pending.stage.value,
                continuation_count=len(segmented.continuations),
            )
        else:
            try:
                # Freeze sidecars in encrypted form even in plaintext rooms: a retry cannot change
                # the payload under the same transaction ID if room encryption turns on later.
                prepared = await prepare_large_message(
                    client,
                    room_id,
                    wire_content,
                    room_encrypted=encryption,
                    prepare_for_encrypted_delivery=True,
                    wait_for_upload_outage=not for_recovery,
                )
            except MatrixSidecarUploadError as error:
                if on_failure is not None:
                    on_failure(MatrixDeliveryFailure(MatrixDeliveryFailureKind.SEND_EXCEPTION, str(error)))
                return False
            except MatrixEventTooLargeError as error:
                failure = MatrixDeliveryFailure(MatrixDeliveryFailureKind.PAYLOAD_TOO_LARGE, str(error))
                if on_failure is not None:
                    on_failure(failure)
                raise PermanentDeliveryError(_matrix_delivery_failure_reason(failure)) from error
        installed = await self.deps.outbox.materialize_matrix_delivery(
            delivery_id=pending.delivery_id,
            stage=pending.stage,
            expected_response_intent=pending.response_intent,
            expected_result=pending.result,
            payload=prepared,
            result=result,
            edits_event_id=edits_event_id,
        )
        if not installed:
            logger.debug("matrix_delivery_materialization_superseded", delivery_id=pending.delivery_id)
        # Even if another process won, claim only reads the payload installed in the outbox.
        return True

    def _final_text_transform(self, identity: ResponseIdentity) -> FinalTextTransform:
        """Return the hook that shapes the answer before its terminal payload is built.

        Applying it here keeps the durable row and the room in agreement: the
        payload is frozen from the transformed text, so there is no later edit
        to lose to a crash.
        """

        async def transform(response_text: str) -> str:
            draft = await self.deps.response_hooks.apply_final_response_transform(
                identity=identity,
                response_text=response_text,
            )
            return draft.response_text

        return transform

    async def finalize_streamed_response(
        self,
        request: FinalizeStreamedResponseRequest,
    ) -> FinalDeliveryOutcome:
        """Run streamed finalization under the fixed shutdown diagnostic boundary."""
        with response_shutdown_phase(ResponseShutdownPhase.FINAL_DELIVERY):
            return await self._finalize_streamed_response(request)

    async def _finalize_streamed_response(  # noqa: PLR0911
        self,
        request: FinalizeStreamedResponseRequest,
    ) -> FinalDeliveryOutcome:
        """Resolve how a finished stream ended from its transport facts, sending a final-only body as a whole answer."""
        stream_outcome = request.stream_transport_outcome
        if stream_outcome.failed and _answer_owed(current_span()):
            # The stream's terminal update failed after it recorded the answer, which the outbox owns, as whole
            # delivery's does.
            return FinalDeliveryOutcome(ending=Owed())
        try:
            streamed_event_id = stream_outcome.last_physical_stream_event_id
            visible_stream_event_id = stream_outcome.visible_event_id
            streamed_text = stream_outcome.visible_body_text
            final_body_candidate = stream_outcome.canonical_final_body_candidate or streamed_text
            if stream_outcome.canonical_final_body_candidate is not None and stream_outcome.visible_body_state in {
                "none",
                "placeholder_only",
            }:
                existing_event_id = request.existing_event_id
                if stream_outcome.visible_body_state == "placeholder_only":
                    existing_event_id = streamed_event_id
                return await self.deliver_final(
                    FinalDeliveryRequest(
                        target=request.target,
                        existing_event_id=existing_event_id,
                        response_text=stream_outcome.canonical_final_body_candidate,
                        identity=request.identity,
                        tool_trace=request.tool_trace,
                        extra_content=request.extra_content,
                    ),
                )

            if stream_outcome.visible_body_state != "visible_body":
                # The span's end notes that the final delivery failed or the turn ended without an answer, or keeps
                # the answer a regeneration that wrote nothing was replacing, as a whole delivery's does.
                cause = FailureCause.DELIVERY_FAILED if stream_outcome.failed else FailureCause.NOTHING_TO_SHOW
                return FinalDeliveryOutcome(
                    ending=Failed(cause),
                    tool_trace=tuple(request.tool_trace or ()),
                    extra_content=request.extra_content,
                )
            if stream_outcome.failed:
                return FinalDeliveryOutcome(
                    ending=Failed(FailureCause.DELIVERY_FAILED),
                    event_id=visible_stream_event_id,
                    is_visible_response=True,
                    final_visible_body=streamed_text,
                    tool_trace=tuple(request.tool_trace or ()),
                    extra_content=request.extra_content,
                )
            # The transform already ran against the answer text, before the
            # terminal payload was built, so the durable outbox row and the
            # room carry the same body. A second edit here is what made them
            # disagree, and losing it to a crash left the room showing raw text.
            assert streamed_event_id is not None
            interactive_response = interactive_response_for_visible_body(
                streamed_text,
                canonical_body_candidate=final_body_candidate,
                stream_interactive_metadata=stream_outcome.interactive_metadata,
            )
            return FinalDeliveryOutcome(
                ending=Completed(),
                event_id=streamed_event_id,
                is_visible_response=True,
                final_visible_body=streamed_text or interactive_response.formatted_text,
                delivery_kind=request.initial_delivery_kind,
                tool_trace=tuple(request.tool_trace or ()),
                extra_content=request.extra_content,
                interactive_metadata=interactive_response.interactive_metadata,
            )
        except asyncio.CancelledError as error:
            return _unfinished_stream_outcome(request, Cancelled(classify_cancel_source(error)))
        except Exception as error:
            self.deps.logger.exception(
                "Unexpected error in finalize_streamed_response",
                correlation_id=request.identity.correlation_id,
            )
            return _unfinished_stream_outcome(request, Failed(FailureCause.ERROR, failure_text(error)))
