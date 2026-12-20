"""Matrix event content conventions for routes, schedules, and replies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mindroom.matrix.event_types import WORKFLOW_RUN_CONTENT_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "CALL_CONTENT_KEY",
    "CALL_TRANSCRIPT_CONTENT_KEY",
    "COMPACTIONS_CONTENT_KEY",
    "COMPACTION_NOTICE_CONTENT_KEY",
    "CONVERSATION_CONTENT_KEY",
    "DURABLE_DELIVERY_ID_KEY",
    "EDIT_REPLACEMENT_ONLY_CONTENT_KEYS",
    "EVENT_NONCE_KEY",
    "EXTERNAL_TRIGGER_ID_KEY",
    "INLINE_MEDIA_CONTENT_KEY",
    "MEMBER_NOTIFICATION_CONTENT_KEY",
    "NONTERMINAL_STREAM_STATUSES",
    "NON_TURN_META_NOTICE_CONTENT_KEYS",
    "REACTIVE_TRIGGER_ID_KEY",
    "REASONING_CONTENT_KEY",
    "REPLY_ID_CONTENT_KEY",
    "RESOLVED_IN_TURN_KEY",
    "ROOM_THREAD_MODE_EVENT_TYPE",
    "ROUTE_DISPOSITION_KEY",
    "ROUTE_EVENT_TYPE",
    "ROUTE_HAS_MEDIA_KEY",
    "ROUTE_PROMPT_FILE_KEY",
    "ROUTE_PROMPT_STRUCTURED_KEY",
    "ROUTE_REVISION_KEY",
    "ROUTE_TEAM_OWNER_KEY",
    "ROUTE_TOO_LARGE_KEY",
    "ROUTE_TOO_LARGE_NOTICE",
    "ROUTE_VOICE_TRANSCRIPTS_KEY",
    "ROUTE_VOICE_TRANSCRIPTS_LIMIT",
    "SCHEDULED_HISTORY_LIMIT_KEY",
    "SCHEDULED_MODEL_KEY",
    "SCHEDULED_SLOT_EVENT_TYPE",
    "SCHEDULED_TASK_EVENT_TYPE",
    "SCHEDULED_TASK_EVENT_TYPES",
    "SCHEDULED_TASK_ID_KEY",
    "SILENT_SCHEDULE_CLEARTEXT_KEY",
    "SILENT_SCHEDULE_EVENT_TYPE",
    "SILENT_SCHEDULE_NO_REPLY_TOKEN",
    "SILENT_SCHEDULE_RUN_CONTENT_KEY",
    "SILENT_SCHEDULE_RUN_EVENT_TYPE",
    "SKILL_REVIEW_NOTICE_CONTENT_KEY",
    "STREAM_STATUS_APPROVAL_PENDING",
    "STREAM_STATUS_CANCELLED",
    "STREAM_STATUS_COMPLETED",
    "STREAM_STATUS_ERROR",
    "STREAM_STATUS_INTERRUPTED",
    "STREAM_STATUS_KEY",
    "STREAM_STATUS_PENDING",
    "STREAM_STATUS_STREAMING",
    "STREAM_VISIBLE_BODY_KEY",
    "STREAM_WARMUP_SUFFIX_KEY",
    "SUPPRESS_PUSH_KEY",
    "THREAD_SUMMARY_CONTENT_KEY",
    "TODO_POKE_CONTENT_KEY",
    "TOOL_TRACE_CONTENT_KEY",
    "TRIGGER_HEALTH_KEY",
    "TRIGGER_HEALTH_SOURCE_KIND",
    "UI_ACTION_CONTENT_KEY",
    "UNFINISHED_REPLY_STATUSES",
    "UNREADABLE_EDIT_NOTICE",
    "UNREADABLE_SIDECAR_NOTICE",
    "collapsed_reply_content",
    "is_member_notification",
    "is_no_reply_prefix",
    "is_silent_schedule_no_report_response",
    "is_standalone_no_reply",
    "without_event_nonce",
    "without_no_report_lines",
]

# The hidden event a room's steward sends to the responder it selected for a message that names nobody.
# Its content holds, under this same key, the responder's Matrix ID as `entity`, optional team member IDs as `entities`, the person's events as
# `event_ids` (the answer replies to the last), and the thread the answer belongs in as `thread_id`.
ROUTE_EVENT_TYPE = "io.mindroom.route"
# On the normalized turn source: whether the steward routed original media, even if registration failed.
ROUTE_HAS_MEDIA_KEY = "io.mindroom.route_has_media"
# Journal-only field outside the normalized message content: which bot may execute a team route.
ROUTE_TEAM_OWNER_KEY = "io.mindroom.route_team_owner"
# In a route's content: whether its `body`, the steward's prompt for the turn, holds the steward's own message tags.
ROUTE_PROMPT_STRUCTURED_KEY = "io.mindroom.route_prompt_structured"
# In a route handed to its responder: the long-text file of a route whose prompt is too long for one event.
ROUTE_PROMPT_FILE_KEY = "io.mindroom.route_prompt_file"
# In a route's content: the turn is too long to read, and its responder posts ROUTE_TOO_LARGE_NOTICE instead of a reply.
ROUTE_TOO_LARGE_KEY = "io.mindroom.route_too_large"
ROUTE_TOO_LARGE_NOTICE = "Your message is too long for me to read."
# In a waiting message's content and its route's: the sender's edit its text is, as [origin_server_ts, event ID].
ROUTE_REVISION_KEY = "io.mindroom.route_revision"
ROUTE_DISPOSITION_KEY = "io.mindroom.route_disposition"
# What a read appends to the body of a message whose long-text file, or later edit, it could not read.
UNREADABLE_SIDECAR_NOTICE = "[The rest of this message could not be loaded.]"
UNREADABLE_EDIT_NOTICE = "[A later edit of this message could not be read.]"
# In a route's content: the steward's transcript of each voice message it routes, by event ID.
ROUTE_VOICE_TRANSCRIPTS_KEY = "io.mindroom.voice_transcripts"
# Transcripts over this many encoded bytes are left to the responder's own checkpoint.
ROUTE_VOICE_TRANSCRIPTS_LIMIT = 16 * 1024

SCHEDULED_HISTORY_LIMIT_KEY = "com.mindroom.history_limit"
SCHEDULED_MODEL_KEY = "com.mindroom.scheduled_model"
SCHEDULED_TASK_ID_KEY = "io.mindroom.scheduled_task_id"
REACTIVE_TRIGGER_ID_KEY = "io.mindroom.reactive_trigger.id"
EXTERNAL_TRIGGER_ID_KEY = "io.mindroom.external_trigger.id"
SILENT_SCHEDULE_EVENT_TYPE = "io.mindroom.scheduled.trigger"
SILENT_SCHEDULE_RUN_EVENT_TYPE = "io.mindroom.scheduled.run"
SILENT_SCHEDULE_RUN_CONTENT_KEY = "io.mindroom.scheduled_run"
SILENT_SCHEDULE_CLEARTEXT_KEY = "io.mindroom.silent_scheduled"
# Room state holding one scheduled task, keyed by its task ID.
SCHEDULED_TASK_EVENT_TYPE = "com.mindroom.scheduled.task"
# Current occupants of reusable slots, keyed by slot token rather than logical task ID.
SCHEDULED_SLOT_EVENT_TYPE = "com.mindroom.scheduled.slot"
SCHEDULED_TASK_EVENT_TYPES = (SCHEDULED_TASK_EVENT_TYPE, SCHEDULED_SLOT_EVENT_TYPE)
SILENT_SCHEDULE_NO_REPLY_TOKEN = "NO_REPLY"  # noqa: S105 - Public no-report marker, not a credential.


def is_no_reply_prefix(text: str) -> bool:
    """Whether the text may yet be a standalone no-report marker, ignoring surrounding whitespace."""
    return SILENT_SCHEDULE_NO_REPLY_TOKEN.casefold().startswith(text.strip().casefold())


def is_standalone_no_reply(text: str) -> bool:
    """Return whether the text holds only the no-report token, in any case."""
    return text.strip().casefold() == SILENT_SCHEDULE_NO_REPLY_TOKEN.casefold()


def is_silent_schedule_no_report_response(response_text: str) -> bool:
    """Return whether one silent-schedule final text reports nothing: it is blank, or its last non-blank line is the token.

    The token matches in any case, and the line holds nothing else, so a report must not end with it.
    """
    lines = response_text.strip().splitlines()
    return not lines or is_standalone_no_reply(lines[-1])


def without_no_report_lines(text: str) -> str:
    """Return ``text`` without lines holding only the no-report token."""
    return "\n".join(line for line in text.splitlines() if not is_standalone_no_reply(line)).rstrip()


def collapsed_reply_content(silent: bool) -> dict[str, bool | str]:
    """Mark a live silent reply as a conversational notice without sending push notifications."""
    if not silent:
        return {}
    return {
        "msgtype": "m.notice",
        "io.mindroom.start_collapsed": True,
        SUPPRESS_PUSH_KEY: True,
        CONVERSATION_CONTENT_KEY: True,
    }


EVENT_NONCE_KEY = "io.mindroom.event_nonce"
STREAM_STATUS_KEY = "io.mindroom.stream_status"
STREAM_STATUS_PENDING = "pending"
STREAM_STATUS_STREAMING = "streaming"
STREAM_STATUS_APPROVAL_PENDING = "approval_pending"
STREAM_STATUS_COMPLETED = "completed"
STREAM_STATUS_CANCELLED = "cancelled"
STREAM_STATUS_INTERRUPTED = "interrupted"
STREAM_STATUS_ERROR = "error"
# A reply with one of these statuses is still being streamed.
NONTERMINAL_STREAM_STATUSES = frozenset({STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING})
# A reply with one of these statuses is still being written or waits for a tool approval.
UNFINISHED_REPLY_STATUSES = frozenset(
    {STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING, STREAM_STATUS_APPROVAL_PENDING},
)
STREAM_VISIBLE_BODY_KEY = "io.mindroom.visible_body"
STREAM_WARMUP_SUFFIX_KEY = "io.mindroom.warmup_suffix"
# The identity of the outbox row a payload was frozen for; a write sent outside the outbox carries none.
DURABLE_DELIVERY_ID_KEY = "io.mindroom.delivery_id"

# Per-message map of encrypted inline <img src="mxc://..."> URIs to their Matrix EncryptedFile descriptors.
INLINE_MEDIA_CONTENT_KEY = "io.mindroom.inline_media"
TOOL_TRACE_CONTENT_KEY = "io.mindroom.tool_trace"
# Rich payloads that belong to a Matrix edit's replacement, not its fallback.
EDIT_REPLACEMENT_ONLY_CONTENT_KEYS = frozenset(
    (INLINE_MEDIA_CONTENT_KEY, TOOL_TRACE_CONTENT_KEY, WORKFLOW_RUN_CONTENT_KEY),
)
# The model reasoning a streamed reply showed, with how long it was observed, on the reply's terminal update.
REASONING_CONTENT_KEY = "io.mindroom.reasoning"
COMPACTION_NOTICE_CONTENT_KEY = "io.mindroom.compaction"
# The automatic history compactions a reply ran, in start order, recorded on the reply itself.
COMPACTIONS_CONTENT_KEY = "io.mindroom.compactions"
SKILL_REVIEW_NOTICE_CONTENT_KEY = "io.mindroom.skill_review"
TODO_POKE_CONTENT_KEY = "io.mindroom.todo_poke"
# Opaque correlation for an original primary reply, not an authorization token.
REPLY_ID_CONTENT_KEY = "io.mindroom.reply_id"
UI_ACTION_CONTENT_KEY = "io.mindroom.ui_action"
MEMBER_NOTIFICATION_CONTENT_KEY = "io.mindroom.member_notification"
# MindRoom runtime meta notices that are never conversation turns (excludes thread summaries).
NON_TURN_META_NOTICE_CONTENT_KEYS = (
    COMPACTION_NOTICE_CONTENT_KEY,
    SKILL_REVIEW_NOTICE_CONTENT_KEY,
    UI_ACTION_CONTENT_KEY,
)
THREAD_SUMMARY_CONTENT_KEY = "io.mindroom.thread_summary"
# Marks a notice that asks its reader to reply in its thread, so clients show it as a conversation, not a status.
CONVERSATION_CONTENT_KEY = "io.mindroom.conversation"
# The row names its call in its content, and so does the transcript message.
CALL_CONTENT_KEY = "io.mindroom.call"
# A finished call's duration and spoken turns by sender ID, on its transcript message.
CALL_TRANSCRIPT_CONTENT_KEY = "io.mindroom.call_transcript"
ROOM_THREAD_MODE_EVENT_TYPE = "io.mindroom.thread_mode"
# Marks a finalized reply or handoff that should not trigger push while work continues.
SUPPRESS_PUSH_KEY = "io.mindroom.suppress_push"
# Marks a managed reply sent by a turn that resolved its thread (or continuing a segmented reply), so it never auto-reopens it.
RESOLVED_IN_TURN_KEY = "io.mindroom.resolved_in_turn"
# Outbound notice metadata, not an inbound turn source.
TRIGGER_HEALTH_SOURCE_KIND = "trigger_health"
TRIGGER_HEALTH_KEY = "io.mindroom.trigger_health"


def is_member_notification(content: Mapping[str, object]) -> bool:
    """Return whether a content layer is marked as a non-dispatching member notification."""
    return content.get(MEMBER_NOTIFICATION_CONTENT_KEY) is True


def without_event_nonce(event_or_content: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a public event view or history payload without private revision proof material.

    Matrix event JSON may contain an edit, earlier content, or bundled events in nested objects and lists.
    Never mutate the original: the live proof still needs the nonce on the decrypted wire event.
    """
    sanitized = dict(event_or_content)
    pending: list[dict[str, Any] | list[Any]] = [sanitized]
    copies: dict[int, dict[str, Any] | list[Any]] = {id(event_or_content): sanitized}

    def copy_child(child: dict[str, Any] | list[Any]) -> dict[str, Any] | list[Any]:
        if (copied := copies.get(id(child))) is None:
            copied = child.copy()
            copies[id(child)] = copied
            pending.append(copied)
        return copied

    # Walk each container once; scalar values need no copying or stack entries.
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            current.pop(EVENT_NONCE_KEY, None)
            for key, value in current.items():
                if isinstance(value, (dict, list)):
                    current[key] = copy_child(value)
        else:
            for index, value in enumerate(current):
                if isinstance(value, (dict, list)):
                    current[index] = copy_child(value)
    return sanitized
