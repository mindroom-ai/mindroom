"""Shared source-kind and dispatch-policy vocabulary for inbound turns."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from mindroom.constants import (
    AUTOMATION_ORIGIN_KEY,
    HOOK_SOURCE_KEY,
    ORIGINAL_SENDER_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SOURCE_KIND_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
)
from mindroom.matrix_content_keys import (
    SCHEDULED_HISTORY_LIMIT_KEY,
    SENDER_AUTHORED_HANDOFF_KEY,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
)

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = [
    "ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND",
    "EDIT_SOURCE_KIND",
    "EXTERNAL_TRIGGER_SOURCE_KIND",
    "HOOK_DISPATCH_SOURCE_KIND",
    "HOOK_SOURCE_KIND",
    "IMAGE_SOURCE_KIND",
    "INTERACTIVE_SELECTION_SOURCE_KIND",
    "MEDIA_SOURCE_KIND",
    "MESSAGE_SOURCE_KIND",
    "REACTIVE_TRIGGER_SOURCE_KIND",
    "SCHEDULED_SOURCE_KIND",
    "SILENT_SCHEDULE_SOURCE_KIND",
    "TRUSTED_INTERNAL_RELAY_SOURCE_KIND",
    "VOICE_SOURCE_KIND",
    "ScheduledHistoryBudget",
    "allows_historical_authorship_claim",
    "automation_origin_from_content",
    "content_owns_per_fire_thread_root",
    "hook_source_from_content",
    "is_automation_source_kind",
    "is_sender_authored_handoff",
    "is_silent_wake_content",
    "is_visible_router_voice_echo_content",
    "per_fire_thread_root_event_id_from_content",
    "scheduled_history_limit_from_content",
    "source_kind_allows_self_authored_ingress",
    "source_kind_allows_trusted_original_sender",
    "source_kind_bypasses_coalescing",
    "source_kind_from_content",
]

MESSAGE_SOURCE_KIND = "message"
VOICE_SOURCE_KIND = "voice"
IMAGE_SOURCE_KIND = "image"
MEDIA_SOURCE_KIND = "media"
EDIT_SOURCE_KIND = "edit"
SCHEDULED_SOURCE_KIND = "scheduled"
HOOK_SOURCE_KIND = "hook"
HOOK_DISPATCH_SOURCE_KIND = "hook_dispatch"
EXTERNAL_TRIGGER_SOURCE_KIND = "external_trigger"
REACTIVE_TRIGGER_SOURCE_KIND = "reactive_trigger"
ACTIVE_THREAD_FOLLOW_UP_SOURCE_KIND = "active_thread_follow_up"
INTERACTIVE_SELECTION_SOURCE_KIND = "interactive_selection"
TRUSTED_INTERNAL_RELAY_SOURCE_KIND = "trusted_internal_relay"
SILENT_SCHEDULE_SOURCE_KIND = "silent_scheduled"
_KNOWN_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        MESSAGE_SOURCE_KIND,
        VOICE_SOURCE_KIND,
        IMAGE_SOURCE_KIND,
        MEDIA_SOURCE_KIND,
        EDIT_SOURCE_KIND,
        SCHEDULED_SOURCE_KIND,
        HOOK_SOURCE_KIND,
        HOOK_DISPATCH_SOURCE_KIND,
        EXTERNAL_TRIGGER_SOURCE_KIND,
        REACTIVE_TRIGGER_SOURCE_KIND,
        TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        SILENT_SCHEDULE_SOURCE_KIND,
    },
)
_AUTOMATION_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        SCHEDULED_SOURCE_KIND,
        HOOK_SOURCE_KIND,
        HOOK_DISPATCH_SOURCE_KIND,
        EXTERNAL_TRIGGER_SOURCE_KIND,
        REACTIVE_TRIGGER_SOURCE_KIND,
        SILENT_SCHEDULE_SOURCE_KIND,
    },
)
_COALESCING_BYPASS_SOURCE_KINDS: frozenset[str] = _AUTOMATION_SOURCE_KINDS | frozenset(
    {
        INTERACTIVE_SELECTION_SOURCE_KIND,
        TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    },
)
_TRUSTED_ORIGINAL_SENDER_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        HOOK_DISPATCH_SOURCE_KIND,
        HOOK_SOURCE_KIND,
        EXTERNAL_TRIGGER_SOURCE_KIND,
        REACTIVE_TRIGGER_SOURCE_KIND,
        SCHEDULED_SOURCE_KIND,
        SILENT_SCHEDULE_SOURCE_KIND,
        TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        VOICE_SOURCE_KIND,
    },
)
_SELF_AUTHORED_INGRESS_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        HOOK_DISPATCH_SOURCE_KIND,
        EXTERNAL_TRIGGER_SOURCE_KIND,
        REACTIVE_TRIGGER_SOURCE_KIND,
    },
)
_PER_FIRE_THREAD_ROOT_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        SCHEDULED_SOURCE_KIND,
        EXTERNAL_TRIGGER_SOURCE_KIND,
        REACTIVE_TRIGGER_SOURCE_KIND,
        TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        # Automations start each prompt in a thread of its own, even for an agent in room mode.
        HOOK_DISPATCH_SOURCE_KIND,
    },
)


@dataclass(frozen=True, slots=True)
class ScheduledHistoryBudget:
    """Trusted per-turn history budget and the scheduled event that owns the prompt."""

    limit: int
    source_event_id: str


def is_automation_source_kind(source_kind: str | None) -> bool:
    """Return whether one source kind is synthetic automation."""
    return source_kind in _AUTOMATION_SOURCE_KINDS


def source_kind_bypasses_coalescing(source_kind: str | None) -> bool:
    """Return whether one source kind must dispatch as a FIFO barrier."""
    return source_kind in _COALESCING_BYPASS_SOURCE_KINDS


def source_kind_allows_trusted_original_sender(source_kind: str | None) -> bool:
    """Return whether trusted senders may promote original-sender metadata for this source kind."""
    return source_kind in _TRUSTED_ORIGINAL_SENDER_SOURCE_KINDS


def source_kind_allows_self_authored_ingress(source_kind: str | None) -> bool:
    """Return whether one self-authored Matrix event may enter dispatch."""
    return source_kind in _SELF_AUTHORED_INGRESS_SOURCE_KINDS


def _source_kind_from_value(value: object) -> str | None:
    """Return a canonical source kind from arbitrary metadata."""
    return value if isinstance(value, str) and value in _KNOWN_SOURCE_KINDS else None


def source_kind_from_content(content: Mapping[str, Any]) -> str | None:
    """Return canonical source-kind metadata from Matrix content."""
    source_kind = content.get(SOURCE_KIND_KEY)
    return _source_kind_from_value(source_kind)


def allows_historical_authorship_claim(content: Mapping[str, Any], *, internal: bool, managed: bool) -> bool:
    """Allow legacy internal claims, but require a managed sender for a marked handoff claim."""
    return internal and (managed or content.get(SENDER_AUTHORED_HANDOFF_KEY) is not True)


def is_sender_authored_handoff(content: Mapping[str, Any], is_human: Callable[[str], bool], *, managed: bool) -> bool:
    """Verify a named handoff from a current managed sender on a human's request."""
    requester = content.get(ORIGINAL_SENDER_KEY)
    return (
        managed
        and content.get(SENDER_AUTHORED_HANDOFF_KEY) is True
        and source_kind_from_content(content) == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
        and isinstance(requester, str)
        and bool(requester)
        and is_human(requester)
    )


def is_silent_wake_content(content: Mapping[str, Any]) -> bool:
    """Recognize silent wake metadata; callers must first authenticate its managed sender."""
    source_kind = source_kind_from_content(content)
    return source_kind == SILENT_SCHEDULE_SOURCE_KIND or (
        source_kind in {REACTIVE_TRIGGER_SOURCE_KIND, EXTERNAL_TRIGGER_SOURCE_KIND}
        and content.get(SILENT_SCHEDULE_CLEARTEXT_KEY) is True
    )


def automation_origin_from_content(content: Mapping[str, Any]) -> str | None:
    """Return the canonical automation source kind from trusted Matrix content (direct or router-relayed)."""
    source_kind = source_kind_from_content(content)
    if is_automation_source_kind(source_kind):
        return source_kind
    relayed_origin = _source_kind_from_value(content.get(AUTOMATION_ORIGIN_KEY))
    return relayed_origin if is_automation_source_kind(relayed_origin) else None


def hook_source_from_content(content: Mapping[str, Any]) -> str | None:
    """Return the hook that posted Matrix content, or None when no hook posted it.

    Hooks post through MindRoom's own accounts, so callers must only ask about content from a trusted sender.
    """
    if source_kind_from_content(content) not in {HOOK_SOURCE_KIND, HOOK_DISPATCH_SOURCE_KIND}:
        return None
    hook_source = content.get(HOOK_SOURCE_KEY)
    return hook_source if isinstance(hook_source, str) and hook_source else "unknown"


def per_fire_thread_root_event_id_from_content(content: Mapping[str, Any]) -> str | None:
    """Return the relayed per-fire thread root annotated on Matrix content."""
    relayed_root_event_id = content.get(PER_FIRE_THREAD_ROOT_EVENT_ID_KEY)
    if isinstance(relayed_root_event_id, str) and relayed_root_event_id:
        return relayed_root_event_id
    return None


def content_owns_per_fire_thread_root(content: Mapping[str, Any]) -> bool:
    """Return whether trusted content explicitly owns a per-fire thread root."""
    if content.get(PER_FIRE_THREAD_ROOT_KEY) is not True:
        return False
    if source_kind_from_content(content) in _PER_FIRE_THREAD_ROOT_SOURCE_KINDS:
        return True
    return per_fire_thread_root_event_id_from_content(content) is not None


def scheduled_history_limit_from_content(content: Mapping[str, Any]) -> int | None:
    """Return the scheduled-turn history limit annotated on Matrix content."""
    value = content.get(SCHEDULED_HISTORY_LIMIT_KEY)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def is_visible_router_voice_echo_content(content: object) -> bool:
    """Return whether Matrix content is a visible router voice transcript echo."""
    if not isinstance(content, Mapping):
        return False
    return cast("Mapping[str, object]", content).get(VISIBLE_ROUTER_VOICE_ECHO_KEY) is True
