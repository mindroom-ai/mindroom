"""Request-scoped execution preparation for prompts and persisted replay."""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING

from mindroom.agent_loop.tools import PreparedTools
from mindroom.attachments.storage import (
    attachment_records_for_visible_message,
    format_attachment_annotation,
    format_omitted_inline_files_note,
)
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.config.resolution import entity_timezone
from mindroom.constants import (
    DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES,
    NON_TURN_META_NOTICE_CONTENT_KEYS,
    ORIGINAL_SENDER_KEY,
    SOURCE_KIND_KEY,
    STREAM_STATUS_CANCELLED,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_ERROR,
    STREAM_STATUS_INTERRUPTED,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
    THREAD_SUMMARY_CONTENT_KEY,
    RuntimePaths,
)
from mindroom.dispatch_source import hook_source_from_content
from mindroom.entity_resolution import current_internal_sender_ids, entity_identity_registry
from mindroom.history.conversation_text import own_thread_message, thread_context_note
from mindroom.history.policy import resolve_history_preparation_inputs
from mindroom.history.request_messages import TurnMessages, with_media
from mindroom.history.request_size import RequestFrame, request_sizer
from mindroom.history.runtime import (
    PreparedScopeHistory,
    finalize_history_preparation,
    prepare_scope_history,
    prepare_unreplayed_scope_history,
)
from mindroom.history.storage import read_scope_seen_event_ids
from mindroom.history.tool_pruning import PRUNED_TOOL_OUTPUT_VERSION
from mindroom.history.types import NO_STORED_HISTORY
from mindroom.llm.messages import EMPTY_META, Message, MessageMeta
from mindroom.llm.provider import ModelRequest
from mindroom.logging_config import get_logger
from mindroom.matrix.client_visible_messages import replace_visible_message
from mindroom.media_inputs import MediaInputs
from mindroom.memory import strip_user_turn_time_prefix
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.streaming import (
    PROGRESS_PLACEHOLDER,
    TEAM_PROGRESS_PLACEHOLDER,
    clean_partial_reply_text,
    is_interrupted_partial_reply,
)
from mindroom.timestamp_formatting import format_timestamp_ms
from mindroom.timing import timed
from mindroom.token_counting.requests import file_tokens_within_budget
from mindroom.tool_jobs.execution import offered_definitions
from mindroom.tool_system.events import has_tool_trace, strip_visible_tool_markers

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping, Sequence
    from pathlib import Path

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.attachments.storage import AttachmentRecord
    from mindroom.config.main import Config
    from mindroom.history.request_size import RequestSizer
    from mindroom.history.session_context import ScopeSessionContext
    from mindroom.history.types import (
        CompactionLifecycle,
        HistoryPreparationInputs,
        PreparedHistoryState,
        ResolvedHistorySettings,
        ResolvedReplayPlan,
    )
    from mindroom.llm.media import File
    from mindroom.llm.provider import ModelProvider, ToolSpec
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.turn_model import TurnModel

logger = get_logger(__name__)

_NO_MEMBER_DISPLAY_NAMES: Mapping[str, str] = MappingProxyType({})

_IN_PROGRESS_REPLY_LABEL = "You (reply still streaming)"
_HOOK_OUTPUT_LABEL = "[posted automatically by hook {hook_source}, not written by you or any agent]"
# Claims about who wrote a message; only MindRoom's own accounts may make them.
_AUTHORSHIP_CLAIM_KEYS = (ORIGINAL_SENDER_KEY, SOURCE_KIND_KEY)
# Notices that are not turns: lifecycle notices describe the runtime, a Chat UI request is a tool
# call's fallback text for other clients (answers and error reports name the canvas themselves),
# and a thread summary is the thread's title.
_NON_TURN_NOTICE_CONTENT_KEYS = (
    *NON_TURN_META_NOTICE_CONTENT_KEYS,
    THREAD_SUMMARY_CONTENT_KEY,
)


class _PartialReplyKind(str, Enum):
    """Classification for a self-authored partial reply preserved in prompt context."""

    IN_PROGRESS = "in_progress"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class _PreparedExecutionContext:
    """Final request-scoped input planning result."""

    turn: TurnMessages
    unseen_event_ids: list[str]
    prepared_history: PreparedHistoryState
    media: MediaInputs = field(default_factory=MediaInputs)

    @property
    def replay_plan(self) -> ResolvedReplayPlan | None:
        """Return the resolved persisted-replay plan for this execution."""
        return self.prepared_history.replay_plan


@dataclass(frozen=True)
class ThreadHistoryRenderLimits:
    """Optional limits for rendering visible thread history back into prompt messages."""

    max_messages: int | None = None
    max_message_length: int | None = None
    missing_sender_label: str | None = None


@dataclass(frozen=True)
class _ThreadAttachmentContext:
    """Bind attachment-record resolution to one room for thread-history rendering."""

    storage_path: Path
    room_id: str | None

    def records_for(self, message: ResolvedVisibleMessage) -> list[AttachmentRecord]:
        return attachment_records_for_visible_message(
            self.storage_path,
            message,
            room_id=message.room_id if message.room_id is not None else self.room_id,
        )


def _classify_partial_reply(
    msg: ResolvedVisibleMessage,
    *,
    active_event_ids: Collection[str],
) -> _PartialReplyKind | None:
    """Classify a self-authored partial reply from persisted stream metadata first."""
    # LEGACY_COMPAT: Body-only terminal suffixes when structured stream status is absent.
    # Legacy format: mindroom.legacy_streaming owns body-only terminal suffix parsing without stream_status.
    # Last legacy release: v2026.3.121; replacement: v2026.3.122 wrote structured stream status.
    # Handling: Structured status wins; consult body markers only when status is absent or unrecognized.
    # Coverage: tests/test_partial_reply_context.py::TestClassifyPartialReply::test_legacy_interrupted_markers_without_metadata_are_interrupted.
    status = msg.stream_status
    if status == STREAM_STATUS_COMPLETED:
        return None
    if status in {STREAM_STATUS_CANCELLED, STREAM_STATUS_ERROR, STREAM_STATUS_INTERRUPTED}:
        return _PartialReplyKind.INTERRUPTED
    if status in {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING}:
        return _PartialReplyKind.IN_PROGRESS if msg.event_id in active_event_ids else _PartialReplyKind.INTERRUPTED
    return _PartialReplyKind.INTERRUPTED if is_interrupted_partial_reply(msg.body) else None


def _has_authorship_claim(message: ResolvedVisibleMessage) -> bool:
    return any(key in message.content for key in _AUTHORSHIP_CLAIM_KEYS)


def _without_untrusted_authorship_claims(
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    config: Config,
    runtime_paths: RuntimePaths,
) -> Sequence[ResolvedVisibleMessage] | None:
    """Drop relay or hook claims that a sender outside MindRoom wrote, so the prompt names each message's real author."""
    if not thread_history or not any(_has_authorship_claim(message) for message in thread_history):
        return thread_history
    internal_sender_ids = current_internal_sender_ids(config, runtime_paths)
    return [
        message
        if message.sender in internal_sender_ids or not _has_authorship_claim(message)
        else replace(message, content={k: v for k, v in message.content.items() if k not in _AUTHORSHIP_CLAIM_KEYS})
        for message in thread_history
    ]


def _relayed_sender(message: ResolvedVisibleMessage) -> str | None:
    """Return the user whose message an internal Matrix sender relayed, or None for a message its sender wrote."""
    original_sender = message.content.get(ORIGINAL_SENDER_KEY)
    return original_sender if isinstance(original_sender, str) and original_sender else None


def _is_own_reply(message: ResolvedVisibleMessage, response_sender_id: str | None) -> bool:
    """Return whether this agent wrote one visible message.

    Relayed user messages and hook output also arrive from the agent's account, but the agent wrote neither.
    Replaying hook progress as assistant turns taught the model to write fake progress lines itself.
    """
    return (
        bool(response_sender_id)
        and message.sender == response_sender_id
        and _relayed_sender(message) is None
        and hook_source_from_content(message.content) is None
    )


def _context_body_from_visible_message(
    message: ResolvedVisibleMessage,
    *,
    response_sender_id: str | None,
) -> str:
    """Return the model-facing body for one visible Matrix message, without marker lines known to be display chrome."""
    # Matrix bodies include human-facing tool markers like "🔧 `tool` [1]".
    # Those markers are display chrome, not conversation content; if we replay
    # them to the model it can continue the pattern as plain text with no trace.
    if has_tool_trace(message.content) or _is_own_reply(message, response_sender_id):
        return strip_visible_tool_markers(message.body)
    return message.body


def _cap_visible_message_body(body: str, max_length: int | None) -> str:
    """Return a body capped for fallback context while marking truncated text."""
    if max_length is None or len(body) <= max_length:
        return body
    if max_length <= 0:
        return ""
    return f"{body[: max_length - 1]}…"


def _context_message_from_visible_message(
    message: ResolvedVisibleMessage,
    *,
    response_sender_id: str | None,
    missing_sender_label: str | None,
    body: str,
    attachment_records: Sequence[AttachmentRecord],
    member_display_names: Mapping[str, str],
) -> Message:
    """Convert one visible Matrix message, whose prompt text is ``body``, into a structured prompt message."""
    annotation = format_attachment_annotation(list(attachment_records))
    msgtype, filename = message.content.get("msgtype"), message.content.get("filename")
    # A media body beside a different file name is a caption (MSC2530); otherwise it can be the file's name, after the
    # time prefix an earlier user turn carries.
    unprefixed = strip_user_turn_time_prefix(str(message.content.get("body", "")))
    captioned = isinstance(filename, str) and bool(filename) and filename != unprefixed
    media_msgtype = (
        msgtype
        if isinstance(msgtype, str) and msgtype in ("m.image", "m.file", "m.audio", "m.video") and not captioned
        else None
    )
    own = _is_own_reply(message, response_sender_id)
    if own and msgtype == "m.audio":
        body = f"[audio message: {body}]"
    if annotation:
        body = f"{body}\n{annotation}" if body else annotation
    hook_source = hook_source_from_content(message.content)
    if hook_source is not None:
        body = f"{_HOOK_OUTPUT_LABEL.format(hook_source=hook_source)}\n{body}"
    event_id = message.event_id or None
    speaker_label = _relayed_sender(message) or message.sender or missing_sender_label
    if speaker_label == _IN_PROGRESS_REPLY_LABEL and response_sender_id is not None:
        # The turn still writing this reply stores it, so this copy is context, not the agent's words.
        return thread_context_note(
            render_msg_tag(sender=response_sender_id, body=f"{speaker_label}: {body}", event_id=event_id),
        )
    sender = speaker_label or ""
    content = render_msg_tag(
        sender=sender,
        body=body,
        event_id=event_id,
        display_name=member_display_names.get(sender),
        sent_by_you=own,
    )
    if own:
        # The agent's own message is a thread message marked as sent by it, never an assistant turn: providers merge
        # that into the answer before it, and the model then ends its answers with what it sent.
        return own_thread_message(content, media_msgtype=media_msgtype)
    return Message(
        role="user",
        content=content,
        meta=MessageMeta(media_msgtype=media_msgtype) if media_msgtype is not None else EMPTY_META,
    )


def _context_messages_from_visible_messages(
    messages: Sequence[ResolvedVisibleMessage],
    *,
    response_sender_id: str | None,
    max_messages: int | None = None,
    max_message_length: int | None = None,
    missing_sender_label: str | None = None,
    attachment_context: _ThreadAttachmentContext | None = None,
    member_display_names: Mapping[str, str] = _NO_MEMBER_DISPLAY_NAMES,
) -> tuple[Message, ...]:
    """Convert visible Matrix context into provider-native message objects."""
    visible_messages = messages[-max_messages:] if max_messages is not None else messages
    context_messages: list[Message] = []
    for message in visible_messages:
        # Strip before length capping so display-only markers do not consume the
        # model-context budget or leave marker-only turns behind.
        body = _context_body_from_visible_message(message, response_sender_id=response_sender_id)
        attachment_records = attachment_context.records_for(message) if attachment_context is not None else []
        capped_body = _cap_visible_message_body(body, max_message_length)
        if not capped_body and not attachment_records:
            continue
        context_messages.append(
            _context_message_from_visible_message(
                replace_visible_message(message, body=capped_body),
                response_sender_id=response_sender_id,
                missing_sender_label=missing_sender_label,
                body=capped_body,
                attachment_records=attachment_records,
                member_display_names=member_display_names,
            ),
        )
    return tuple(context_messages)


def _messages_with_capped_context(
    with_context: Callable[[Sequence[Message]], TurnMessages],
    context_messages: Sequence[Message],
    *,
    config: Config,
    static_token_budget: int,
    turn_tokens: Callable[[TurnMessages], int],
) -> TurnMessages:
    """Return the turn ``with_context`` builds around the newest context-message suffix that fits the static budget.

    ``turn_tokens`` sizes a request holding a turn and no history.
    """

    def fits(turn: TurnMessages) -> bool:
        return turn_tokens(turn) <= static_token_budget

    def newest_from(start: int) -> TurnMessages:
        # Tell the agent older messages were dropped; the marker counts against the same budget.
        marker = config.render_prompt("THREAD_HISTORY_OMITTED_MARKER_TEMPLATE", omitted_count=start)
        return with_context([thread_context_note(marker), *context_messages[start:]])

    full_messages = with_context(context_messages)
    if fits(full_messages):
        return full_messages
    if not fits(newest_from(len(context_messages))):
        return with_context(())
    # Binary search the oldest start that fits; every start ``high`` takes was measured to fit.
    low, high = 1, len(context_messages)
    while low < high:
        middle = (low + high) // 2
        if fits(newest_from(middle)):
            high = middle
        else:
            low = middle + 1
    return newest_from(high)


def render_current_prompt(
    prompt: str,
    *,
    config: Config,
    timezone: str,
    sender_id: str | None,
    timestamp_ms: float | None,
    event_id: str | None,
    structured: bool,
    member_display_names: Mapping[str, str],
) -> str:
    """Render the current user message with the same attribution for live requests and saved workflow replies."""
    if sender_id is None:
        return prompt
    block = (
        prompt
        if structured
        else render_msg_tag(
            sender=sender_id,
            body=prompt,
            event_id=event_id,
            ts=format_timestamp_ms(timestamp_ms, timezone=timezone),
            display_name=member_display_names.get(sender_id),
        )
    )
    return f"{config.get_prompt('CURRENT_MESSAGE_PROMPT_INTRO')}{block}"


def _messages_with_current_prompt(
    prompt: str,
    *,
    context_messages: Sequence[Message] = (),
    transient_context_messages: Sequence[Message] = (),
    prompt_meta: MessageMeta = EMPTY_META,
    current_sender_id: str | None = None,
    current_timestamp_ms: float | None = None,
    current_event_id: str | None = None,
    current_prompt_is_structured: bool = False,
    config: Config,
    timezone: str,
    member_display_names: Mapping[str, str] = _NO_MEMBER_DISPLAY_NAMES,
) -> TurnMessages:
    """Return the canonical live turn: its context messages, the current user prompt, and its transient context."""
    current_prompt = render_current_prompt(
        prompt,
        config=config,
        timezone=timezone,
        sender_id=current_sender_id,
        timestamp_ms=current_timestamp_ms,
        event_id=current_event_id,
        structured=current_prompt_is_structured,
        member_display_names=member_display_names,
    )
    return TurnMessages(
        prompt=Message(role="user", content=current_prompt, meta=prompt_meta),
        context=tuple(deepcopy(message) for message in context_messages),
        transient=tuple(deepcopy(message) for message in transient_context_messages),
    )


def transient_turn_messages(ctx: ResponseTurnContext, standing: str) -> tuple[Message, ...]:
    """Place standing context before the runtime's separate turn-start messages."""
    stem = (Message(role="user", content=standing, is_turn_context=True),) if standing else ()
    return (*stem, *ctx.runtime_context_messages)


def render_prepared_messages_text(messages: Sequence[Message]) -> str:
    """Render canonical request messages to text for logs and prompt previews."""
    return "\n\n".join(str(message.content) for message in messages if message.content)


def _build_unseen_context_messages(
    prompt: str,
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    transient_context_messages: Sequence[Message],
    prompt_meta: MessageMeta = EMPTY_META,
    seen_event_ids: set[str],
    current_event_id: str,
    active_event_ids: Collection[str],
    response_sender_id: str | None,
    current_sender_id: str | None,
    member_display_names: Mapping[str, str],
    current_timestamp_ms: float | None,
    prompt_event_id: str | None,
    current_prompt_is_structured: bool,
    config: Config,
    timezone: str,
    attachment_context: _ThreadAttachmentContext | None,
) -> tuple[TurnMessages, list[str]]:
    """Return the canonical turn for unseen thread context plus the current prompt, and the unseen event ids."""
    history_before_current = _thread_history_before_current_event(thread_history, current_event_id)
    unseen_messages, in_progress_event_ids = _get_unseen_messages_for_sender(
        history_before_current or (),
        sender_id=response_sender_id,
        seen_event_ids=seen_event_ids,
        current_event_id=current_event_id,
        active_event_ids=active_event_ids,
    )
    context_messages = _context_messages_from_visible_messages(
        unseen_messages,
        response_sender_id=response_sender_id,
        attachment_context=attachment_context,
        member_display_names=member_display_names,
    )
    # Unseen context keeps only in-progress drafts of this sender, so only their header can apply.
    if in_progress_event_ids:
        context_messages = (
            thread_context_note(config.get_prompt("IN_PROGRESS_PARTIAL_REPLY_HEADER")),
            *context_messages,
        )
    return (
        _messages_with_current_prompt(
            prompt,
            context_messages=context_messages,
            transient_context_messages=transient_context_messages,
            prompt_meta=prompt_meta,
            current_sender_id=current_sender_id,
            current_timestamp_ms=current_timestamp_ms,
            current_event_id=prompt_event_id,
            current_prompt_is_structured=current_prompt_is_structured,
            config=config,
            timezone=timezone,
            member_display_names=member_display_names,
        ),
        _get_unseen_event_ids_for_metadata(
            unseen_messages,
            in_progress_event_ids=in_progress_event_ids,
        ),
    )


def _build_thread_history_messages(
    prompt: str,
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    *,
    transient_context_messages: Sequence[Message],
    prompt_meta: MessageMeta = EMPTY_META,
    response_sender_id: str | None,
    current_sender_id: str | None,
    member_display_names: Mapping[str, str],
    current_timestamp_ms: float | None,
    current_event_id: str | None,
    current_prompt_is_structured: bool,
    config: Config,
    timezone: str,
    max_messages: int | None,
    max_message_length: int | None,
    missing_sender_label: str | None,
    static_token_budget: int | None,
    turn_tokens: Callable[[TurnMessages], int],
    attachment_context: _ThreadAttachmentContext | None,
    prompt_note: str | None = None,
) -> TurnMessages:
    """Return the canonical turn for fallback full-thread replay."""

    def with_context(context_messages: Sequence[Message] = ()) -> TurnMessages:
        turn = _messages_with_current_prompt(
            prompt,
            context_messages=context_messages,
            transient_context_messages=transient_context_messages,
            prompt_meta=prompt_meta,
            current_sender_id=current_sender_id,
            current_timestamp_ms=current_timestamp_ms,
            current_event_id=current_event_id,
            current_prompt_is_structured=current_prompt_is_structured,
            config=config,
            timezone=timezone,
            member_display_names=member_display_names,
        )
        return _with_prompt_note(turn, prompt_note)

    if not thread_history:
        return with_context()
    context_messages = _context_messages_from_visible_messages(
        thread_history,
        response_sender_id=response_sender_id,
        max_messages=max_messages,
        max_message_length=max_message_length,
        missing_sender_label=missing_sender_label,
        attachment_context=attachment_context,
        member_display_names=member_display_names,
    )
    if static_token_budget is not None:
        return _messages_with_capped_context(
            with_context,
            context_messages,
            config=config,
            static_token_budget=static_token_budget,
            turn_tokens=turn_tokens,
        )
    return with_context(context_messages)


def _thread_history_before_current_event(
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    current_event_id: str | None,
) -> Sequence[ResolvedVisibleMessage] | None:
    """Return full-context fallback history up to, but not including, the current event."""
    if not thread_history or current_event_id is None:
        return thread_history
    preceding_messages: list[ResolvedVisibleMessage] = []
    for msg in thread_history:
        if msg.event_id == current_event_id:
            return tuple(preceding_messages)
        preceding_messages.append(msg)
    return tuple(preceding_messages)


def _thread_history_with_scheduled_budget(
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    *,
    current_event_id: str | None,
    source_event_id: str,
    history_limit: int,
) -> Sequence[ResolvedVisibleMessage] | None:
    """Keep the current prompt event plus at most the newest prior history messages."""
    if not thread_history:
        return thread_history

    history_through_current: list[ResolvedVisibleMessage] = []
    for message in thread_history:
        history_through_current.append(message)
        if current_event_id is not None and message.event_id == current_event_id:
            break

    prompt_event_ids = {source_event_id}
    if current_event_id is not None:
        prompt_event_ids.add(current_event_id)
    history_indices = [
        index for index, message in enumerate(history_through_current) if message.event_id not in prompt_event_ids
    ]
    selected_indices = set(history_indices[-history_limit:]) if history_limit > 0 else set()
    return tuple(
        message
        for index, message in enumerate(history_through_current)
        if index in selected_indices or message.event_id == current_event_id
    )


def _sanitize_thread_history_for_replay(
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    response_sender_id: str | None,
    active_event_ids: Collection[str],
) -> tuple[ResolvedVisibleMessage, ...]:
    """Apply unseen-context sanitization before fallback full-thread replay."""
    sanitized, _ = _get_unseen_messages_for_sender(
        thread_history,
        sender_id=response_sender_id,
        seen_event_ids=set(),
        current_event_id=None,
        active_event_ids=active_event_ids,
    )
    return tuple(sanitized)


def _get_unseen_event_ids_for_metadata(
    unseen_messages: list[ResolvedVisibleMessage],
    *,
    in_progress_event_ids: set[str],
) -> list[str]:
    """Return unseen event IDs that should be persisted as consumed by this run."""
    event_ids: list[str] = []
    for msg in unseen_messages:
        event_id = msg.event_id
        if event_id in in_progress_event_ids:
            continue
        event_ids.append(event_id)
        if msg.latest_event_id != event_id:
            event_ids.append(msg.latest_event_id)
    return event_ids


def _has_nothing_to_read(msg: ResolvedVisibleMessage) -> bool:
    """Return whether one message is a notice rather than a turn, or a streamed reply showing only its placeholder.

    MindRoom redacts a placeholder whose answer is suppressed, so recording one as consumed would let that tidy-up
    remove the history of whoever read it.
    """
    content = msg.content
    if isinstance(content, dict) and any(key in content for key in _NON_TURN_NOTICE_CONTENT_KEYS):
        return True
    return msg.stream_status is not None and msg.body.strip() in {PROGRESS_PLACEHOLDER, TEAM_PROGRESS_PLACEHOLDER}


def _get_unseen_messages_for_sender(
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    sender_id: str | None,
    seen_event_ids: set[str],
    current_event_id: str | None,
    active_event_ids: Collection[str],
) -> tuple[list[ResolvedVisibleMessage], set[str]]:
    """Return one sender's unseen messages, without its interrupted drafts, and the ids of its in-progress drafts."""
    unseen: list[ResolvedVisibleMessage] = []
    in_progress_event_ids: set[str] = set()
    for msg in thread_history:
        event_id = msg.event_id
        if event_id and event_id in seen_event_ids:
            continue
        if current_event_id and event_id == current_event_id:
            continue
        if _has_nothing_to_read(msg):
            continue
        if _is_own_reply(msg, sender_id):
            partial_kind = _classify_partial_reply(
                msg,
                active_event_ids=active_event_ids,
            )
            if partial_kind is _PartialReplyKind.INTERRUPTED:
                continue
            if partial_kind is _PartialReplyKind.IN_PROGRESS:
                # Strip live status notes before the canonical interrupted replay marker is added.
                cleaned_body = clean_partial_reply_text(msg.body)
                if not cleaned_body:
                    continue
                in_progress_event_ids.add(event_id)
                unseen.append(replace_visible_message(msg, sender=_IN_PROGRESS_REPLY_LABEL, body=cleaned_body))
                continue
        unseen.append(msg)
    return unseen, in_progress_event_ids


def _scope_seen_event_ids(scope_context: ScopeSessionContext | None) -> set[str]:
    """Return currently persisted seen IDs for one open prepared scope."""
    if scope_context is None or scope_context.session is None:
        return set()
    return read_scope_seen_event_ids(scope_context.storage, scope_context.session)


def _prepared_history_with_scheduled_limit(
    prepared_history: PreparedHistoryState,
    max_persisted_messages: int,
) -> PreparedHistoryState:
    """Limit persisted replay for this scheduled turn without permitting sticky pruning."""
    prepared_history = replace(prepared_history, allow_tool_output_pruning=False)
    if max_persisted_messages <= 0:
        return replace(
            prepared_history,
            replay_plan=NO_STORED_HISTORY,
            replays_persisted_history=False,
        )
    plan = prepared_history.replay_plan
    if plan is None or not plan.add_history_to_context or plan.mode == "disabled":
        return prepared_history
    if plan.num_history_messages is not None and plan.num_history_messages <= max_persisted_messages:
        return prepared_history
    return replace(
        prepared_history,
        replay_plan=replace(
            plan,
            mode="limited",
            num_history_messages=max_persisted_messages,
        ),
    )


@timed("system_prompt_assembly.history_prepare.finalize")
async def _finalize_prepared_history(
    *,
    prepared_scope_history: PreparedScopeHistory,
    frame: RequestFrame,
    pipeline_timing: DispatchPipelineTiming | None = None,
) -> PreparedHistoryState:
    # Planning reads the caller's live session in a worker; drain it before cancellation lets the caller change it.
    return await run_coroutine_until_complete(
        asyncio.to_thread(
            finalize_history_preparation,
            prepared_scope_history=prepared_scope_history,
            frame=frame,
            pipeline_timing=pipeline_timing,
        ),
    )


def _with_prompt_note(turn: TurnMessages, note: str | None) -> TurnMessages:
    """Append ``note`` to ``turn.prompt`` outside any ``<msg>`` tag so every request of the turn carries it."""
    if not note:
        return turn
    content = turn.prompt.content
    return replace(turn, prompt=replace(turn.prompt, content=f"{content}\n\n{note}" if content else note))


def _select_inline_file_media(
    model: ModelProvider,
    frame: Callable[[TurnMessages], RequestFrame],
    media: MediaInputs,
    turn: TurnMessages,
    limit: int | None,
    scope_context: ScopeSessionContext | None,
) -> tuple[MediaInputs, str | None]:
    """Keep incoming ``media.files`` within the turn's auto-inline file budgets, preserving non-file media untouched.

    Text files are bounded by both ``DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES`` (50 KiB) and half the remaining
    headroom below ``limit``. PDFs and binary documents are bounded only by half the remaining headroom (unbounded
    when ``limit`` is None).
    """
    if not media.files:
        return media, None
    remaining_headroom: int | None = None
    if limit is not None:
        session = scope_context.session if scope_context is not None else None
        summary = session.summary if session is not None else None
        base_request = frame(with_media(turn, replace(media, files=()))).request(summary=summary)
        base_tokens = model.request_tokens(base_request)
        remaining_headroom = max(0, limit - base_tokens) // 2

    kept_files: list[File] = []
    omitted_files: list[File] = []
    remaining_text_bytes = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
    for file in media.files:
        counted = file_tokens_within_budget(
            model.token_counter,
            file,
            text_byte_budget=remaining_text_bytes,
            headroom_budget=remaining_headroom,
        )
        if counted is not None:
            tokens, text_bytes_used = counted
            kept_files.append(file)
            remaining_text_bytes -= text_bytes_used
            if remaining_headroom is not None:
                remaining_headroom -= tokens
        else:
            omitted_files.append(file)
    if not omitted_files:
        return media, None
    return replace(media, files=tuple(kept_files)), format_omitted_inline_files_note(omitted_files)


def _prepare_turn_media(
    model: ModelProvider,
    frame: Callable[[TurnMessages], RequestFrame],
    media: MediaInputs,
    turn: TurnMessages,
    limit: int | None,
    scope_context: ScopeSessionContext | None,
) -> tuple[MediaInputs, str | None, Callable[[TurnMessages], RequestFrame]]:
    """Select auto-inlined files, build their omission note, and attach kept media to ``frame`` when it fits."""
    selected_media, omission_note = _select_inline_file_media(model, frame, media, turn, limit, scope_context)
    noted_turn = _with_prompt_note(turn, omission_note)
    prepared_frame = _frame_holding_attachments(model, frame, selected_media, noted_turn, limit, scope_context)
    return selected_media, omission_note, prepared_frame


def _frame_holding_attachments(
    model: ModelProvider,
    frame: Callable[[TurnMessages], RequestFrame],
    media: MediaInputs,
    turn: TurnMessages,
    limit: int | None,
    scope_context: ScopeSessionContext | None,
) -> Callable[[TurnMessages], RequestFrame]:
    """Return ``frame`` with ``media`` on the prompt when a request holding them, ``turn``, and the summary fits ``limit``.

    ``turn`` is what the reply cannot trim, and ``scope_context`` the scope whose summary it replays: the whole turn
    and the scope for a reply that replays stored history, and the turn without its thread and no scope for one whose
    thread stands in for that history. Attachments estimated past ``limit`` beside them are left to the media fallback,
    which drops them if the provider refuses, so an estimate that runs high trims the history but never fails the reply
    or drops history it would keep.
    """
    if not media.has_any():
        return frame

    def media_frame(sent: TurnMessages) -> RequestFrame:
        return frame(with_media(sent, media))

    session = scope_context.session if scope_context is not None else None
    summary = session.summary if session is not None else None
    if limit is None or model.request_tokens(media_frame(turn).request(summary=summary)) <= limit:
        return media_frame
    return frame


def _turn_tokens(model: ModelProvider, frame: Callable[[TurnMessages], RequestFrame], turn: TurnMessages) -> int:
    """Return the size of a request that holds ``turn`` and no history."""
    return model.request_tokens(frame(turn).request())


async def _prepare_scope_history_and_final_messages(
    *,
    replays_scope_history: bool,
    sizer: RequestSizer,
    frame: RequestFrame,
    resolved_inputs: HistoryPreparationInputs,
    runtime_paths: RuntimePaths,
    config: Config,
    scope_context: ScopeSessionContext | None,
    compaction_lifecycle: CompactionLifecycle | None,
    pipeline_timing: DispatchPipelineTiming | None,
    allow_native_and_pruning: bool,
    scheduled_persisted_limit: int | None,
    pruned_tool_output_version: int,
    raw_provisional_messages: TurnMessages,
    provisional_messages: TurnMessages,
    provisional_unseen_event_ids: list[str],
    turn_messages: Callable[[set[str]], tuple[TurnMessages, list[str]]],
    omission_note: str | None,
    refresh_seen_event_ids: bool,
) -> tuple[PreparedScopeHistory, TurnMessages, TurnMessages, list[str]]:
    """Prepare durable scope history when the turn may replay it, otherwise build an unreplayed scope state."""
    if not replays_scope_history:
        prepared_scope_history = await prepare_unreplayed_scope_history(
            sizer=sizer,
            frame=frame,
            resolved_inputs=resolved_inputs,
            pruned_tool_output_version=pruned_tool_output_version,
        )
        return prepared_scope_history, raw_provisional_messages, provisional_messages, provisional_unseen_event_ids
    prepared_scope_history = await prepare_scope_history(
        sizer=sizer,
        frame=frame,
        resolved_inputs=resolved_inputs,
        runtime_paths=runtime_paths,
        config=config,
        scope_context=scope_context,
        compaction_lifecycle=compaction_lifecycle,
        pipeline_timing=pipeline_timing,
        allow_native_compaction=allow_native_and_pruning,
        allow_tool_output_pruning=allow_native_and_pruning,
        pruned_tool_output_version=pruned_tool_output_version,
        max_persisted_messages=scheduled_persisted_limit,
    )
    seen_event_ids = (
        await run_blocking_until_complete(_scope_seen_event_ids, scope_context) if refresh_seen_event_ids else set()
    )
    raw_final_messages, unseen_event_ids = turn_messages(seen_event_ids)
    return (
        prepared_scope_history,
        raw_final_messages,
        _with_prompt_note(raw_final_messages, omission_note),
        unseen_event_ids,
    )


async def _prepare_execution_context_common(
    ctx: ResponseTurnContext,
    *,
    scope_context: ScopeSessionContext | None,
    prompt: str,
    transient_context_messages: Sequence[Message] = (),
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    response_sender_id: str | None,
    current_sender_id: str | None,
    member_display_names: Mapping[str, str] = _NO_MEMBER_DISPLAY_NAMES,
    current_timestamp_ms: float | None = None,
    current_event_id: str | None = None,
    current_prompt_is_structured: bool = False,
    config: Config,
    runtime_paths: RuntimePaths,
    timezone: str,
    resolved_inputs: HistoryPreparationInputs,
    compaction_lifecycle: CompactionLifecycle | None,
    frame: Callable[[TurnMessages], RequestFrame],
    sizer: RequestSizer,
    thread_history_render_limits: ThreadHistoryRenderLimits | None = None,
    attachment_context: _ThreadAttachmentContext | None = None,
    pipeline_timing: DispatchPipelineTiming | None = None,
    pruned_tool_output_version: int,
) -> _PreparedExecutionContext:
    """Prepare one request-scoped prompt/replay plan after unseen-thread handling.

    ``timezone`` is the zone the current message's time is written in. ``frame`` holds what the run's requests hold
    around the scope's history for a turn, and ``sizer`` sizes them; each size holds the media ``ctx`` puts on the
    prompt when they fit beside what the reply cannot trim (``_frame_holding_attachments``). A fallback thread replay
    stands in for persisted replay, so ``resolved_inputs``' request limit bounds it too.
    """
    history_boundary_event_id = ctx.history_boundary_event_id or ctx.reply_to_event_id
    # The prompt already holds a route's named messages; the current one stays as the history's boundary.
    held = set(ctx.prompt_source_event_ids) - {history_boundary_event_id}
    thread_history = thread_history and [message for message in thread_history if message.event_id not in held]
    active_event_ids = ctx.active_event_ids
    scheduled_history_budget = ctx.scheduled_history_budget
    if scheduled_history_budget is not None:
        thread_history = _thread_history_with_scheduled_budget(
            thread_history,
            current_event_id=history_boundary_event_id,
            source_event_id=scheduled_history_budget.source_event_id,
            history_limit=scheduled_history_budget.limit,
        )
    # Compacted history's seen ids are read from the summary rows; keep that SQLite read off the loop.
    seen_event_ids = (
        set()
        if scheduled_history_budget is not None and scheduled_history_budget.limit <= 0
        else await run_blocking_until_complete(_scope_seen_event_ids, scope_context)
    )

    def turn_messages(seen_event_ids: set[str]) -> tuple[TurnMessages, list[str]]:
        """Return the turn, with the thread's unseen context when it has a history boundary, and the unseen ids."""
        if not (history_boundary_event_id and thread_history):
            return _messages_with_current_prompt(
                prompt,
                transient_context_messages=transient_context_messages,
                prompt_meta=ctx.prompt_meta,
                current_sender_id=current_sender_id,
                current_timestamp_ms=current_timestamp_ms,
                current_event_id=current_event_id,
                current_prompt_is_structured=current_prompt_is_structured,
                config=config,
                timezone=timezone,
                member_display_names=member_display_names,
            ), []
        return _build_unseen_context_messages(
            prompt,
            thread_history,
            transient_context_messages=transient_context_messages,
            prompt_meta=ctx.prompt_meta,
            seen_event_ids=seen_event_ids,
            current_event_id=history_boundary_event_id,
            active_event_ids=active_event_ids,
            response_sender_id=response_sender_id,
            current_sender_id=current_sender_id,
            current_timestamp_ms=current_timestamp_ms,
            prompt_event_id=current_event_id,
            current_prompt_is_structured=current_prompt_is_structured,
            config=config,
            timezone=timezone,
            attachment_context=attachment_context,
            member_display_names=member_display_names,
        )

    raw_provisional_messages, provisional_unseen_event_ids = turn_messages(seen_event_ids)
    scheduled_persisted_limit = (
        max(0, scheduled_history_budget.limit - len(raw_provisional_messages.context))
        if scheduled_history_budget is not None
        else None
    )
    replays_scope_history = scheduled_persisted_limit is None or scheduled_persisted_limit > 0
    raw_media = ctx.media or MediaInputs()
    limit = resolved_inputs.execution_plan.limit_tokens
    media, omission_note, replay_frame = await asyncio.to_thread(
        _prepare_turn_media,
        sizer.model,
        frame,
        raw_media,
        raw_provisional_messages,
        limit,
        scope_context if replays_scope_history else None,
    )
    provisional_messages = _with_prompt_note(raw_provisional_messages, omission_note)
    (
        prepared_scope_history,
        raw_final_messages,
        final_messages,
        unseen_event_ids,
    ) = await _prepare_scope_history_and_final_messages(
        replays_scope_history=replays_scope_history,
        sizer=sizer,
        frame=replay_frame(provisional_messages),
        resolved_inputs=resolved_inputs,
        runtime_paths=runtime_paths,
        config=config,
        scope_context=scope_context,
        compaction_lifecycle=compaction_lifecycle,
        pipeline_timing=pipeline_timing,
        allow_native_and_pruning=scheduled_history_budget is None,
        scheduled_persisted_limit=scheduled_persisted_limit,
        pruned_tool_output_version=pruned_tool_output_version,
        raw_provisional_messages=raw_provisional_messages,
        provisional_messages=provisional_messages,
        provisional_unseen_event_ids=provisional_unseen_event_ids,
        turn_messages=turn_messages,
        omission_note=omission_note,
        refresh_seen_event_ids=bool(history_boundary_event_id and thread_history),
    )

    prepared_history = await _finalize_prepared_history(
        prepared_scope_history=prepared_scope_history,
        frame=replay_frame(final_messages),
        pipeline_timing=pipeline_timing,
    )
    if scheduled_history_budget is not None:
        prepared_history = _prepared_history_with_scheduled_limit(
            prepared_history,
            max(0, scheduled_history_budget.limit - len(final_messages.context)),
        )
    if pipeline_timing is not None:
        pipeline_timing.mark("prompt_assembly_start")
    if not prepared_history.replays_persisted_history and thread_history:
        fallback_thread_history = _thread_history_before_current_event(thread_history, history_boundary_event_id)
        if fallback_thread_history is not None:
            fallback_thread_history = _sanitize_thread_history_for_replay(
                fallback_thread_history,
                response_sender_id=response_sender_id,
                active_event_ids=active_event_ids,
            )
        render_limits = thread_history_render_limits or ThreadHistoryRenderLimits()
        # The thread is fitted beside what the reply cannot trim without it, and the reply replays no summary.
        media, fallback_omission_note, fallback_frame = await asyncio.to_thread(
            _prepare_turn_media,
            sizer.model,
            frame,
            raw_media,
            replace(raw_final_messages, context=()),
            limit,
            None,
        )
        turn_tokens = partial(_turn_tokens, sizer.model, fallback_frame)
        # Fitting the thread to the budget counts it repeatedly, so it runs in a worker thread.
        final_messages = await asyncio.to_thread(
            _build_thread_history_messages,
            prompt,
            fallback_thread_history,
            transient_context_messages=transient_context_messages,
            prompt_meta=ctx.prompt_meta,
            response_sender_id=response_sender_id,
            current_sender_id=current_sender_id,
            current_timestamp_ms=current_timestamp_ms,
            current_event_id=current_event_id,
            current_prompt_is_structured=current_prompt_is_structured,
            config=config,
            timezone=timezone,
            max_messages=render_limits.max_messages,
            max_message_length=render_limits.max_message_length,
            missing_sender_label=render_limits.missing_sender_label,
            static_token_budget=limit,
            turn_tokens=turn_tokens,
            attachment_context=attachment_context,
            member_display_names=member_display_names,
            prompt_note=fallback_omission_note,
        )
        fallback_context_tokens = await asyncio.to_thread(turn_tokens, final_messages)
        if prepared_history.replay_plan is not None:
            fallback_context_tokens += prepared_history.replay_plan.estimated_tokens
        prepared_history = replace(prepared_history, prepared_context_tokens=fallback_context_tokens)
    if pipeline_timing is not None:
        pipeline_timing.mark("prompt_assembly_ready")

    return _PreparedExecutionContext(
        turn=final_messages,
        unseen_event_ids=unseen_event_ids,
        prepared_history=prepared_history,
        media=media,
    )


@timed("system_prompt_assembly.history_prepare")
async def prepare_agent_execution_context(
    ctx: ResponseTurnContext,
    *,
    scope_context: ScopeSessionContext | None,
    build: AgentBuild,
    system_messages: Sequence[Message],
    prompt: str,
    transient_context_messages: Sequence[Message],
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    runtime_paths: RuntimePaths,
    config: Config,
    resolved_runtime_model: TurnModel,
    compaction_lifecycle: CompactionLifecycle | None,
    current_sender_id: str | None,
    current_timestamp_ms: float | None,
    current_event_id: str | None,
    current_prompt_is_structured: bool,
    outside_matrix: bool,
    pipeline_timing: DispatchPipelineTiming | None,
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION,
) -> _PreparedExecutionContext:
    """Prepare one agent's final prompt and replay plan for the current call.

    ``system_messages`` are the turn's rendered system messages, which size the static part of every request, and
    ``resolved_runtime_model`` the model the turn runs on, whose window bounds its history.
    """
    agent_name = ctx.entity_label
    response_sender = None
    if not outside_matrix:
        response_sender_id = entity_identity_registry(config, runtime_paths).current_ids.get(agent_name)
        response_sender = response_sender_id.full_id if response_sender_id is not None else None
    offered = PreparedTools(functions=build.spec.model_functions).specs()
    tools = offered_definitions(build.tool_jobs, offered) if build.tool_jobs is not None else offered
    frame = partial(RequestFrame, replace(build.request_template, tools=tools), tuple(system_messages))
    sizer = request_sizer(build.spec.model, config, resolved_runtime_model.model_name)
    return await _prepare_execution_context_common(
        ctx,
        scope_context=scope_context,
        prompt=prompt,
        transient_context_messages=transient_context_messages,
        thread_history=_without_untrusted_authorship_claims(thread_history, config, runtime_paths),
        response_sender_id=response_sender,
        current_sender_id=current_sender_id,
        member_display_names=ctx.member_display_names,
        current_timestamp_ms=current_timestamp_ms,
        current_event_id=current_event_id,
        current_prompt_is_structured=current_prompt_is_structured,
        config=config,
        runtime_paths=runtime_paths,
        timezone=entity_timezone(config, agent_name),
        resolved_inputs=resolve_history_preparation_inputs(
            config=config,
            history_settings=build.history_settings,
            active_model_name=resolved_runtime_model.model_name,
            active_context_window=resolved_runtime_model.context_window,
        ),
        compaction_lifecycle=compaction_lifecycle,
        frame=frame,
        sizer=sizer,
        attachment_context=_ThreadAttachmentContext(
            storage_path=runtime_paths.storage_root,
            room_id=ctx.room_id,
        ),
        pipeline_timing=pipeline_timing,
        pruned_tool_output_version=pruned_tool_output_version,
    )


@timed("system_prompt_assembly.history_prepare")
async def prepare_bound_team_run_context(
    ctx: ResponseTurnContext,
    *,
    scope_context: ScopeSessionContext,
    leader_system_messages: Sequence[Message],
    leader_tools: Sequence[ToolSpec],
    model: ModelProvider,
    prompt: str,
    transient_context_messages: Sequence[Message] = (),
    thread_history: Sequence[ResolvedVisibleMessage] | None,
    runtime_paths: RuntimePaths,
    config: Config,
    timezone: str,
    history_settings: ResolvedHistorySettings,
    active_model_name: str,
    active_context_window: int | None,
    response_sender_id: str | None = None,
    current_sender_id: str | None = None,
    current_timestamp_ms: float | None = None,
    current_event_id: str | None = None,
    current_prompt_is_structured: bool = False,
    compaction_lifecycle: CompactionLifecycle | None = None,
    thread_history_render_limits: ThreadHistoryRenderLimits | None = None,
    pipeline_timing: DispatchPipelineTiming | None = None,
    pruned_tool_output_version: int = PRUNED_TOOL_OUTPUT_VERSION,
) -> _PreparedExecutionContext:
    """Prepare one bound team scope for the current call.

    ``leader_system_messages`` and ``leader_tools`` size the static part of every leader request; the delegation tool
    the run adds is among them. ``history_settings`` are the built team's, whose replay policy and compaction config
    the scope follows.
    """
    frame = partial(RequestFrame, ModelRequest(messages=(), tools=tuple(leader_tools)), tuple(leader_system_messages))
    sizer = request_sizer(model, config, active_model_name)
    return await _prepare_execution_context_common(
        ctx,
        scope_context=scope_context,
        prompt=prompt,
        transient_context_messages=transient_context_messages,
        thread_history=_without_untrusted_authorship_claims(thread_history, config, runtime_paths),
        response_sender_id=response_sender_id,
        current_sender_id=current_sender_id,
        member_display_names=ctx.member_display_names,
        current_timestamp_ms=current_timestamp_ms,
        current_event_id=current_event_id,
        current_prompt_is_structured=current_prompt_is_structured,
        config=config,
        runtime_paths=runtime_paths,
        timezone=timezone,
        resolved_inputs=resolve_history_preparation_inputs(
            config=config,
            history_settings=history_settings,
            active_model_name=active_model_name,
            active_context_window=active_context_window,
        ),
        compaction_lifecycle=compaction_lifecycle,
        frame=frame,
        sizer=sizer,
        thread_history_render_limits=thread_history_render_limits,
        attachment_context=_ThreadAttachmentContext(
            storage_path=runtime_paths.storage_root,
            room_id=ctx.room_id,
        ),
        pipeline_timing=pipeline_timing,
        pruned_tool_output_version=pruned_tool_output_version,
    )
