"""Pure decision rules for automatically reopening resolved Matrix threads on new replies."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mindroom.constants import VISIBLE_ROUTER_VOICE_ECHO_KEY
from mindroom.event_journal.projection import replacement_target, thread_root
from mindroom.matrix_content_keys import (
    NONTERMINAL_STREAM_STATUSES,
    RESOLVED_IN_TURN_KEY,
    STREAM_STATUS_COMPLETED,
    STREAM_STATUS_ERROR,
    STREAM_STATUS_KEY,
    is_member_notification,
    is_quiet_progress,
)
from mindroom.thread_snooze import THREAD_SNOOZE_CONTENT_KEY

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mindroom.event_journal.projection import ProjectedEvent

_TOOL_APPROVAL_EVENT_TYPE = "io.mindroom.tool_approval"
# Mirrors SECRET_REQUEST_CONTENT_KEY (secret_requests.py) and WORKFLOW_QUESTION_CONTENT_KEY (matrix/event_types.py).
_ACTIONABLE_NOTICE_CARD_STATUSES = (
    ("io.mindroom.secret_request", "pending"),
    ("io.mindroom.workflow_question", "open"),
)
_QUALIFYING_MESSAGE_TYPES = frozenset({"m.text", "m.emote", "m.image", "m.audio", "m.video", "m.file", "m.location"})

__all__ = ["extract_auto_reopen_promotion", "extract_auto_reopen_reply"]


def _event_origin_server_ts(source: Mapping[str, object]) -> int | None:
    """Return an event's integer ``origin_server_ts`` in ms, rejecting booleans and non-integers."""
    ts = source.get("origin_server_ts")
    return ts if type(ts) is int else None


def _qualifies_event_kind(event_type: object, content: Mapping[str, object], is_managed: Callable[[], bool]) -> bool:
    if event_type == "m.room.message":
        msgtype = content.get("msgtype")
        if isinstance(msgtype, str) and msgtype in _QUALIFYING_MESSAGE_TYPES:
            return True
        if msgtype == "m.notice":
            status = content.get(STREAM_STATUS_KEY)
            is_actionable_card = any(
                isinstance(card := content.get(key), dict) and card.get("status") == expected_status
                for key, expected_status in _ACTIONABLE_NOTICE_CARD_STATUSES
            )
            return (
                (isinstance(status, str) and status in NONTERMINAL_STREAM_STATUSES) or is_actionable_card
            ) and is_managed()
        return False
    return event_type == "m.sticker" or (event_type == _TOOL_APPROVAL_EVENT_TYPE and is_managed())


def extract_auto_reopen_reply(
    source: Mapping[str, object],
    *,
    sender_is_managed: Callable[[str], bool],
) -> tuple[str, str, int] | None:
    """Return ``(thread_root_id, event_id, origin_server_ts)`` when cleartext ``source`` is a qualifying new reply."""
    event_id, sender, raw_content = source.get("event_id"), source.get("sender"), source.get("content")
    origin_server_ts = _event_origin_server_ts(source)
    if (
        "state_key" in source
        or not isinstance(event_id, str)
        or not event_id
        or not isinstance(sender, str)
        or not sender
        or origin_server_ts is None
        or not isinstance(raw_content, dict)
    ):
        return None

    content = cast("Mapping[str, object]", raw_content)
    thread_root_id = thread_root(content) if replacement_target(content) is None else None
    if not thread_root_id or thread_root_id == event_id or is_member_notification(content):
        return None

    managed: bool | None = None

    def is_managed() -> bool:
        nonlocal managed
        if managed is None:
            managed = sender_is_managed(sender)
        return managed

    if (
        is_quiet_progress(content)
        or THREAD_SNOOZE_CONTENT_KEY in content
        or content.get(RESOLVED_IN_TURN_KEY) is True
        or content.get(VISIBLE_ROUTER_VOICE_ECHO_KEY) is True
    ) and is_managed():
        return None
    if not _qualifies_event_kind(source.get("type"), content, is_managed):
        return None
    return thread_root_id, event_id, origin_server_ts


def extract_auto_reopen_promotion(
    parent: ProjectedEvent,
    edit: ProjectedEvent,
    *,
    sender_is_managed: Callable[[str], bool],
) -> tuple[str, str, int] | None:
    """Use a verified promotion's edit identity and timestamp, not the quiet create's."""
    root = parent.thread_id
    replacement = edit.content.get("m.new_content")
    if (
        root is None
        or root == parent.event_id
        or parent.room_id != edit.room_id
        or parent.sender != edit.sender
        or parent.event_type != "m.room.message"
        or edit.event_type != "m.room.message"
        or edit.replaces_event_id != parent.event_id
        or not sender_is_managed(edit.sender)
        or not is_quiet_progress(parent.content)
        or not isinstance(replacement, dict)
        or replacement.get("msgtype") != "m.text"
        or replacement.get(STREAM_STATUS_KEY) not in (STREAM_STATUS_COMPLETED, STREAM_STATUS_ERROR)
        or replacement.get(RESOLVED_IN_TURN_KEY) is True
        or edit.content.get(RESOLVED_IN_TURN_KEY) is True
    ):
        return None
    return root, edit.event_id, edit.origin_server_ts
