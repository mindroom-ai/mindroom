"""Matrix event types and envelope checks shared across protocol layers."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = [
    "ACTIVE_RUNS_EVENT_TYPE",
    "AUTO_APPROVE_WINDOWS_EVENT_TYPE",
    "BACKGROUND_JOBS_EVENT_TYPE",
    "CALL_ENCRYPTION_KEYS_EVENT_TYPE",
    "CALL_MEMBER_EVENT_TYPE",
    "MINDROOM_ACCOUNTS_EVENT_TYPE",
    "MINDROOM_SERVER_EVENT_TYPE",
    "POLL_END_EVENT_TYPES",
    "POLL_EVENT_TYPES",
    "POLL_RESPONSE_EVENT_TYPES",
    "POLL_START_EVENT_TYPES",
    "ROOM_SETTINGS_EVENT_TYPE",
    "ROUTER_BINDING_EVENT_TYPE",
    "RTC_NOTIFICATION_EVENT_TYPE",
    "STABLE_POLL_END_TYPE",
    "STABLE_POLL_RESPONSE_TYPE",
    "STABLE_POLL_START_TYPE",
    "UNSTABLE_POLL_END_TYPE",
    "UNSTABLE_POLL_RESPONSE_TYPE",
    "UNSTABLE_POLL_START_TYPE",
    "WORKFLOW_ANSWER_EVENT_TYPE",
    "WORKFLOW_ANSWER_REJECTED_EVENT_TYPE",
    "WORKFLOW_CONTROL_EVENT_TYPE",
    "WORKFLOW_FRAME_EVENT_TYPE",
    "WORKFLOW_QUESTION_CONTENT_KEY",
    "WORKFLOW_RUN_CONTENT_KEY",
    "is_poll_end_type",
    "is_poll_response_type",
    "is_poll_start_type",
    "is_timeline_event",
]

CALL_MEMBER_EVENT_TYPE = "org.matrix.msc3401.call.member"
CALL_ENCRYPTION_KEYS_EVENT_TYPE = "io.element.call.encryption_keys"
RTC_NOTIFICATION_EVENT_TYPE = "org.matrix.msc4075.rtc.notification"
# Each agent publishes its live background jobs as state keyed by its own user ID, for a client jobs bar.
BACKGROUND_JOBS_EVENT_TYPE = "io.mindroom.background_jobs"
# Each agent publishes its live reply runs as state keyed by its own user ID, for client thread-card working state.
ACTIVE_RUNS_EVENT_TYPE = "io.mindroom.active_runs"
# Each entity publishes its runtime's origin, whether it has a worker computer, and its role, keyed by its own user ID,
# so MindRoom Chat finds its MindRoom server without a typed URL and shows what the entity does.
MINDROOM_SERVER_EVENT_TYPE = "io.mindroom.server"
# The room's steward publishes its open `!auto_approve` windows as state keyed by its own user ID, for a client indicator.
AUTO_APPROVE_WINDOWS_EVENT_TYPE = "io.mindroom.auto_approve"
# The steward triggers reconciliation, and the bound account publishes the roster under its own user ID when eligible.
# Otherwise the steward publishes under its own user ID; Chat trusts only a sender and state key matching the binding.
MINDROOM_ACCOUNTS_EVENT_TYPE = "io.mindroom.accounts"
# The room's steward names itself under the name today's clients read, state key "", content `{"user_id": ...}`.
# It keeps the default state level, so MindRoom Chat trusts a binding only ordinary members cannot write.
# Chat folds voice echoes from that bound account and from accounts listed in its trusted roster.
ROUTER_BINDING_EVENT_TYPE = "io.mindroom.router"
# The live graph of a workflow run: ephemeral frames, sent as `io.mindroom.subagents` frames are.
WORKFLOW_FRAME_EVENT_TYPE = "io.mindroom.workflow"
# The card of a workflow run: a notice of the run's agent that carries the run under this content key, and is edited.
WORKFLOW_RUN_CONTENT_KEY = "io.mindroom.workflow_run"
# The card of a workflow run's question to its requester: a notice that carries the question under this content key.
WORKFLOW_QUESTION_CONTENT_KEY = "io.mindroom.workflow_question"
# A person's answer to such a card, `{run, node, option | text}` as a reply to it, and why one did not count.
WORKFLOW_ANSWER_EVENT_TYPE = "io.mindroom.workflow_answer"
WORKFLOW_ANSWER_REJECTED_EVENT_TYPE = "io.mindroom.workflow_answer_rejected"
# What a person's client sends to act on a workflow run: `{run, action}` in the run's thread.
WORKFLOW_CONTROL_EVENT_TYPE = "io.mindroom.workflow_control"
# Room admins set per-room MindRoom settings, one state event per setting keyed by its name, content `{"value": ...}`.
ROOM_SETTINGS_EVENT_TYPE = "io.mindroom.room_settings"


STABLE_POLL_START_TYPE = "m.poll.start"
UNSTABLE_POLL_START_TYPE = "org.matrix.msc3381.poll.start"
STABLE_POLL_RESPONSE_TYPE = "m.poll.response"
UNSTABLE_POLL_RESPONSE_TYPE = "org.matrix.msc3381.poll.response"
STABLE_POLL_END_TYPE = "m.poll.end"
UNSTABLE_POLL_END_TYPE = "org.matrix.msc3381.poll.end"
POLL_START_EVENT_TYPES = (STABLE_POLL_START_TYPE, UNSTABLE_POLL_START_TYPE)
POLL_RESPONSE_EVENT_TYPES = (STABLE_POLL_RESPONSE_TYPE, UNSTABLE_POLL_RESPONSE_TYPE)
POLL_END_EVENT_TYPES = (STABLE_POLL_END_TYPE, UNSTABLE_POLL_END_TYPE)
POLL_EVENT_TYPES = (*POLL_START_EVENT_TYPES, *POLL_RESPONSE_EVENT_TYPES, *POLL_END_EVENT_TYPES)


def is_poll_start_type(event_type: str | None) -> bool:
    """Whether this is either wire spelling of a poll start."""
    return event_type in POLL_START_EVENT_TYPES


def is_poll_response_type(event_type: str | None) -> bool:
    """Whether this is either wire spelling of a poll response."""
    return event_type in POLL_RESPONSE_EVENT_TYPES


def is_poll_end_type(event_type: str | None) -> bool:
    """Whether this is either wire spelling of a poll end."""
    return event_type in POLL_END_EVENT_TYPES


def is_timeline_event(source: Mapping[str, object]) -> bool:
    """Whether an event was written to the timeline rather than to a state slot."""
    return "state_key" not in source
