"""Shared source-kind and dispatch-policy vocabulary for inbound turns."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from mindroom.constants import (
    AUTOMATION_ORIGIN_KEY,
    HOOK_SOURCE_KEY,
    PER_FIRE_THREAD_ROOT_EVENT_ID_KEY,
    PER_FIRE_THREAD_ROOT_KEY,
    SCHEDULED_HISTORY_LIMIT_KEY,
    SILENT_SCHEDULE_CLEARTEXT_KEY,
    SOURCE_KIND_KEY,
    VISIBLE_ROUTER_VOICE_ECHO_KEY,
)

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
    "automation_origin_from_content",
    "content_owns_per_fire_thread_root",
    "hook_source_from_content",
    "is_automation_source_kind",
    "is_silent_wake_content",
    "is_visible_router_voice_echo_content",
    "is_voice_event",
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


@runtime_checkable
class _HasContent(Protocol):
    content: Mapping[str, object]


@runtime_checkable
class _HasSource(Protocol):
    source: Mapping[str, object]


@runtime_checkable
class _HasSourceKind(Protocol):
    source_kind: str


@runtime_checkable
class _HasSender(Protocol):
    sender: str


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


def _trusted_source_kind_from_event_content(
    event_or_envelope: object,
    *,
    sender_is_trusted: Callable[[str], bool] | None,
) -> str | None:
    if sender_is_trusted is None or not isinstance(event_or_envelope, _HasSender):
        return None
    if not sender_is_trusted(event_or_envelope.sender):
        return None
    if isinstance(event_or_envelope, _HasContent):
        return source_kind_from_content(cast("Mapping[str, Any]", event_or_envelope.content))
    if not isinstance(event_or_envelope, _HasSource):
        return None
    content = event_or_envelope.source.get("content")
    if not isinstance(content, Mapping):
        return None
    return source_kind_from_content(cast("Mapping[str, Any]", content))


def is_voice_event(
    event_or_envelope: object,
    *,
    sender_is_trusted: Callable[[str], bool] | None = None,
) -> bool:
    """Return whether one event, history message, or envelope originated from voice."""
    source_kind = (
        event_or_envelope.source_kind
        if isinstance(event_or_envelope, _HasSourceKind)
        else _trusted_source_kind_from_event_content(
            event_or_envelope,
            sender_is_trusted=sender_is_trusted,
        )
    )
    return source_kind == VOICE_SOURCE_KIND
